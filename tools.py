from ast import Not
import datetime
from fileinput import filename
import io
from math import trunc
import pathlib
import pickle
from random import sample
import re
import uuid
import time
import json
from subprocess import Popen, PIPE

import gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as td
from torch.distributions import transforms
from torch.utils.tensorboard import SummaryWriter


import torch
from torch import half, nn
from torch.nn import functional as F
from torch import distributions as torchd
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter




class RequireGrad:
    """
    RequiresGrad：上下文管理器，进入时将整个模型设为需梯度，退出时关闭梯度。
    用于临时开启模型参数的 requires_grad。
    """
    def __init__(self, model):
        self._model = model
        
    def __enter__(self):
        self._model.require_grad_(requires_grad=True)
        
    def __exit__(self, *args):
        self._model.requires_grad_(requires_grad=False)
        
class TimeRecording:
    """
    使用 torch.cuda.Event 记录 GPU 上的耗时，并在退出时同步并打印耗时（秒）
    """
    def __init__(self, comment):
        self._comment = comment 
        
    def __enter__(self):
        self._st = torch.cuda.Event(enable_timing=True)
        self._nd = torch.cuda.Event(enable_timing=True)
        self._st.record()
        
    def __exit__(self, *args):
        self._nd.record()
        torch.cuda.synchronize() # 用于确保前面的CUDA操作已经完成，并在需要对CUDA操作计时或者确保任务完成时使用
        print(self._comment, self._st.elapsed_time(self._nd) / 1000.0, "seconds")
        

class Logger:
    """
    封装了 TensorBoard 的 SummaryWriter 并管理标量、图片、视频缓存。
    write() 会把当前缓存写入 TensorBoard 并把标量追加到 metrics.jsonl。
    video 写入部分将浮点图像缩放到 uint8，并对 shape 进行一系列转置以匹配 
    SummaryWriter 的期望格式。
    """
    def __init__(self, logdir, step):
        self._logdir = logdir
        self._writer = SummaryWriter(log_dir=str(logdir), max_queue=1000) 
        self._last_step = None
        self._last_time = None
        self._scalars = {}
        self._images = {}
        self._videos = {}
        self.step = step
    
    def scalar(self, name, value):
        self._scalars[name] = float(value)
        
    def image(self, name, value):
        self._images[name] = np.array(value)

    def video(self, name, value):
        self._videos[name] = np.array(value)
        
    def write(self, fps=False):
        scalars = list(self._scalars.items())
        if fps:
            scalars.append(('fps', self._compute_fps(self.step)))
        print(f'[{self.step}]', ' / '.join(f'{k} {v:.1f}' for k, v in scalars))
        with (self._logdir / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps({'step': self.step, **dict(scalars)}) + '\n')
            
        for name ,value in scalars:
            self._writer.add_scalar('scalars/' + name, value, self.step)
        
        for name, value in self._images.items():
            self._writer.add_image(name, value, self.step)
            
        for name, value in self._videos.items():
            name = name if isinstance(name, str) else name.decode('utf-8')
            if np.isinstance(value.dtype, np.floating):
                value = np.clip(value * 255, 0, 255).astype(np.uint8)   
                
            B, T, H, W, C = value.shape
            value = value.transpose(1, 4, 2, 0, 3).reshape((1, T, C, H, B*W))
            self._writer.add_video(name, value, self.step, 16)
            
        self._writer.flush()
        self._scalars = {}
        self._images = {}
        self._videos = {}
 
            
    def _compute_fps(self, step):
        if self._last_step in None:
            self._last_time = time.time()
            self._last_step = step
            return 0
        steps = step - self._last_step
        duration = time.time() - self._last_time
        self._last_time += duration
        self._last_step = step
        return steps / duration
        
        
    def offline_scalar(self, name, value, step):
        self._writer.add_scalar('scalars/'+name, value, step)

    def offline_video(self, name, value, step):
        if np.issubdtype(value.dtype, np.floating):
            value = np.clip(255 * value, 0, 255).astype(np.uint8)
        B, T, H, W, C = value.shape
        value = value.transpose(1, 4, 2, 0, 3).reshape((1, T, C, H, B*W))
        self._writer.add_video(name, value, step, 16)
                
        

def simulate(agent, envs, steps=0, episodes=0, state=None):
    # Initialize or unpack simulation state.
    """
    提供了一个并行/批量环境采样循环，可在多个 env 上交替 reset/step，
    调用 agent 获取动作，并累计 step/episode 信息返回状态以便恢复。
    支持 agent 返回 torch 张量或字典动作。
    """
    if state is None:
        step, episode = 0, 0
        done = np.ones(len(envs), np.bool)
        length = np.zeros(len(envs), np.int32)
        obs = [None] * len(envs)
        agent_state = None
        reward = [0] *len(envs)
    else:
        step, episode, done, length, obs, agent_state, reward = state
    while (steps and step < steps) or (episodes and episode < episodes):
        # reset envs if necessary
        if done.any():
            indices = [index for index, d in enumerate(done) if d]
            results = [envs[i].reset() for i in indices]
            for index, result in zip(indices, results):
                observation, info = result
                obs[index] = observation
            reward = [reward[i]*(1-done[i]) for i in range(len(envs))]
            
        # step agents
        obs = {k: np.stack([o[k] for o in obs]) for k in obs[0]}
        action, agent_state = agent(obs, done, agent_state, reward)
        if isinstance(action, dict):
            action = [
            {k: np.array(action[k][i].detach().cpu()) for k in action}
            for i in range(len(envs))]
        else:
            action = np.array(action)
        assert len(action) == len(envs) 
        # step envs.
        results = [e.step(a) for e, a in zip(envs, action)]
        obs, reward, done = zip(*[p[:3] for p in results])
        obs = list(obs)
        reward = list(reward)
        done = np.stack(done)
        episode += int(done.sum())
        length += 1
        step += (done * length).sum()
        length *= (1 - done)
    return (step - steps, episode - episodes, done, length, obs, agent_state, reward)

def save_episodes(directory, episodes):
    """"
    功能：将若干 episode（每个为 dict，键通常为 'image','reward','action' 等数组）压缩写入 
        directory 下的 .npz 文件。文件名包含时间戳、随机 id 与 episode 长度。
    输入：directory（路径字符串或 Path），episodes（可迭代，每项为 dict，
        且各值都是可被 np.savez_compressed 接收的数组）。
    输出：返回写入的文件 Path 列表。
    gotchas：通过 BytesIO 暂存然后原子写入，避免写出半成品；
        但磁盘/内存开销大时需注意。保证每个 episode 都有 'reward' 键（用来计算 length）。
    """
    directory = pathlib.Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
    filenames = []
    for episode in episodes:
        identifier = str(uuid.uuid4().hex)
        length = len(episode['reward'])
        filename = directory  / f'{timestamp}-{identifier}-{length}.npz'
        with io.BytesIO() as f1:
            np.savez_compressed(f1, **episode)
            with filename.open('wb') as f2:
                f2.write(f1.read())
        filenames.append(filename)
    return filenames

def from_generator(generator, batch_size):
    """
    功能：从一个生成器持续取 batch_size 个 episode（或样本），把同一键的数据堆成一个批次，再以 dict 形式 yield（即把 list of dict -> dict of stacked arrays）。
    输入：generator（yield dict），batch_size（int）。
    输出：yield dict，每个值为 shape (batch_size, ... ) 的 ndarray。
    假设：生成器每次产物的 key 集合与形状一致；所有同一键的数据可通过 np.stack 合并（维度兼容）。
    gotchas：若某个样本键下数组形状不一致会抛异常；这是常见问题，通常需要提前做 padding/cropping。
    """
    while True:
        batch = []
        for _ in range(batch_size):
            batch.append(next(generator))
        data = {}
        for key in batch[0].keys():
            data[key] = []
            for i in range(batch_size):
                data[key].append(batch[i][key])
            data[key] = np.stack(data[key], 0)
        yield data
        
        
def sample_episodes(episodes, length=None, balance=False, seed=0):
    """"
    功能：无限迭代地随机选取 episodes（传入是 dict of episodes），对于可选的 length，会从长轨迹中抽取子段返回；balance 试图改变索引分布。
    输入：
    episodes：dict 或 mapping，value 为单个 episode dict（各键为 ndarray 且第一维是 time）。
    length：若给定，从 episode 中截取长度为 length 的连续片段。
    balance：布尔，想做“平衡”抽样时的策略（项目代码中含歧义）。
    seed：随机种子。
    输出：生成器，yield 单个 episode（或其子段）。
    gotchas：
    代码使用 numpy RandomState（可复现），但索引选择逻辑有小细节与偏差（见下）。
    对短于 length 的 episode 会跳过并打印信息。
    若 episodes 很多且在内存中，会占用大量内存（episode 已被 load 到内存）。
    """
    random = np.random.RandomState(seed)
    keys = list(episodes.keys())
    if not keys:
        raise ValueError("No episodes provided to sample_episodes.")
    while True:
        # 随机选择一个 episode
        episode = random.choice(list(episodes.values()))
        if length:
            total = len(next(iter(episode.values())))
            available = total - length
            if available < 1:
                # 跳过太短的轨迹
                print(f'Skipped short episode of length {available}.')
                continue
            if balance:
                index = min(random.randint(0, total), available)
            else:
                index = int(random.randint(0, available + 1))
            episode = {k: v[index: index + length] for k, v in episode.items()}
        yield episode
                
def load_episodes(directory, limit=None, reverse=True):
    """
    功能：从目录读取 .npz 文件为 episodes（字典，键为文件名字符串，值为 episode dict），
        按时间或反序遍历并可设置累积长度上限 limit（以 reward 长度计）。
    输入：directory（Path），limit（int，累计采样步数或 None），reverse（是否倒序读取）。
    输出：返回 dict {filename_str: episode_dict}。
    gotchas：抓取异常时仅打印并跳过损坏文件；返回的 episode 值为 numpy 对象字典（已提取数组）。
        total 增加为 len(reward)-1（通常把步数定义为 transitions 而非 frames），需与上游一致。
    """
    directory = pathlib.Path(directory).expanduser()
    episodes = {}
    total = 0
    if reverse:
        for filename in reversed(sorted(directory.glob('*.npz'))):
            try:
                with filename.open('rb') as f:
                    episode = np.load(f)
                    episode = {k: episode[k] for k in episode.keys()}
            except Exception as e:
                print(f'Could not load episode {filename}: {e}')
                continue
            episodes[str(filename)] = episode
            total += len(episode['reward']) - 1
            if limit and total >= limit:
                break
    else:
        for filename in sorted(directory.glob('*.npz')):
            try:
                with filename.open('rb') as f:
                    episode = np.load(f)
                    episode = {k: episode[k] for k in episode.keys()}
            except Exception as e:
                print(f'Could not load episode: {e}')
                continue
            episodes[str(filename)] = episode
            total += len(episode['reward']) - 1
            if limit and total >= limit:
                break
    return episodes
    
class SampleDist:
    """
    基于采样（sampling）来近似一个概率分布的统计量
    """
    def __init__(self, dist, samples=100):
        self._dist = dist
        self._samples = samples
        
    @property
    def name(self):
        return 'SampleDist'
    
    def __getattr__(self, name):
        return getattr(self._dist, name)
    
    def mean(self):
        samples = self._dist.sample(self._samples)
        return torch.mean(samples, dim=0)
    def mode(self):
        sample = self._dist.sample(self._samples)
        log_prob = self._dist.log_prob(sample)
        return sample[torch.argmax(log_prob)][0]
    
    def entropy(self):
        sample = self._dist.sample(self._samples)
        logprob = self.log_prob(sample)
        return - torch.mean(logprob, dim=0)
    
class ContDist:
    """
    连续分布，主要用于处理 可以重参数化采样 的分布
    """
    def __init__(self, dist=None):
        super().__init__()
        self._dist = dist
        self.mean = dist.mean

    def __getattr__(self, name):
        return getattr(self._dist, name)
    
    def entropy(self):
        return self._dist.entropy()
    
    def mode(self):
        return self._dist.mean
    
    def sample(self, sample_shape=()):
        # 可重参数化采样
        return self._dist.rsample(sample_shape)
    
    def log_prob(self, x):
        # 返回输入样本的对数概率
        return self._dist.log_prob(x)
    
class Bernoulli:
    """
    对 伯努利分布的一个可导包装器,针对的是 二值随机变量（0 或 1）
    """
    def __init__(self, dist=None):
        super().__init__()
        self._dist = dist
        self.mean = dist.mean

    def __getattr__(self, name):
        return getattr(self._dist, name)
    
    def entropy(self):
        return self._dist.entropy()
    
    def mode(self):
        # 直通梯度（straight-through estimator, STE）
        _mode = torch.round(self._dist.mean)
        return _mode.detach()  + self._dist.mean - self._dist.mean.detach()
    
    def sample(self, sample_shape=()):
        return self._dist.rsample(sample_shape)
    
    def log_prob(self, x):
        # logp(x∣p)=xlog(p)+(1−x)log(1−p)
        _logits = self._dist.base_dist.logits
        log_probs0 = -F.softplus(_logits)
        log_probs1 = -F.softplus(-_logits)

        return log_probs0 * (1-x) + log_probs1 * x


class UnnormalizedHuber(torchd.normal.Normal):
    """
    用“Huber 似然”（Huber loss）定义一个“未归一化的概率分布”
    """

    def __init__(self, loc, scale, threshold=1, **kwargs):
        super().__init__(loc, scale, **kwargs)
        self._threshold = threshold

    def log_prob(self, event):
        return -(torch.sqrt(
            (event - self.mean) ** 2 + self._threshold ** 2) - self._threshold)

    def mode(self):
        return self.mean

class SafeTruncatedNormal(torchd.normal.Normal):
    """
    1.截断（truncate） → 限制采样值在 [low, high] 范围内；

    2.梯度安全（safe gradient） → 使用一种“直通估计器（Straight-Through Estimator）”技巧，让截断操作仍可反向传播；

    3. 缩放（mult） → 在采样后乘一个倍率（例如动作范围缩放）；

    从而在采样时保证：数值上不会越界；梯度上仍然可训练（不会阻断）。
    """
    def __init__(self, loc, scale, low, high, clip=1e-6, mult=1):
        super().__init__(loc, scale)
        self._low = low
        self._high = high
        self._clip = clip
        self._mult = mult

    def sample(self, sample_shape):
        event = super().sample(sample_shape)
        if self._clip:
            clipped = torch.clip(event, self._low + self._clip,
            self._high - self._clip)
        event = event - event.detach() + clipped.detach()
        if self._mult:
            event *= self._mult
        return event
class TanhBijector(torchd.Transform):
    """
    将一个无界的高斯分布 (Normal) 映射到有界范围[-1, 1]

    """
    def __init__(self):
        super().__init__()

    def _call(self, x):  # 正向变换
        return torch.tanh(x)

    def _inverse(self, y):  # 反向变换
        y = torch.clamp(y, -0.99999997, 0.99999997)
        return 0.5 * (torch.log1p(y) - torch.log1p(-y))  # atanh(y)

    def log_abs_det_jacobian(self, x, y):
        # log|dy/dx| = log(1 - tanh(x)^2)
        # 为数值稳定，使用 softplus 形式
        return 2.0 * (torch.log(torch.tensor(2.0)) - x - F.softplus(-2.0 * x))
    
    
def static_scan_for_lambda_return(fn, inputs, start):
    last = start
    indices = range(inputs[0].shape[0])
    indices = reversed(indices)
    flag = True
    for index in indices:
        inp = lambda x: (_input[x] for _input in inputs)
        last = fn(last, *inp(index))
        if flag:
            outputs = last
            flag = False
        else:
            outputs = torch.cat([outputs, last], dim=-1)
    outputs = torch.reshape(outputs, [outputs.shape[0], outputs.shape[1], 1])
    outputs = torch.unbind(outputs, dim=0)
    return outputs



class Optimizer():
    
    def __init__(
        self,
        name,
        parameters,
        lr,
        eps=1e-4,
        clip=None,
        wd=None,
        wd_pattern=r'.*',
        opt='adam',
        use_amp=False,
    ):
        assert 0 <= wd <1
        assert not clip or 1 <= clip
        use_amp = use_amp and torch.cuda.is_available()
        self._name = name
        self._parameters = parameters
        self._clip = clip
        self._wd = wd
        self._wd_pattern = wd_pattern
        self._opt = {
            'adam': lambda: torch.optim.Adam(
                parameters,
                lr=lr,
                eps=eps,
            ),
            'nadam': lambda: torch.optim.NAdam(
                parameters,
                lr=lr,
                eps=eps,
            ),
            'adamax': lambda: torch.optim.Adamax(
                parameters,
                lr=lr,
                eps=eps,
            ),
            'sgd': lambda: torch.optim.SGD(
                parameters,
                lr=lr,
            ),
            'momentum': lambda: torch.optim.SGD(
                parameters,
                lr=lr,
                momentum=0.9,
            ),
        }[opt]()
        self._scaler = torch.amp.GradScaler("cuda",enabled=use_amp)

    def __call__(self, loss, params, retain_graph=False):
        assert len(loss.shape) == 0, loss.shape
        metrics = {}
        metrics[f'{self._name}_loss'] = loss.detach().item()
        # 反向传播
        self._scaler.scale(loss).backward() # 使用 torch.cuda.amp.GradScaler 来自动缩放 loss
        self._scaler.unscale_(self._opt)
        norm = torch.nn.utils.clip_grad_norm_(params, self._clip)
        if self._wd:
            self._apply_weight_decay(params)
        self._scaler.step(self._opt)
        self._scaler.update()
        self._opt.zero_grad()
        metrics[f'{self._name}_grad_norm'] = norm.item()
        return metrics    
    
    def _apply_weight_decay(self, varibs):
        nontrivial = (self._wd_pattern != r'.*')
        if nontrivial:
            raise NotImplementedError("Custom weight decay pattern not implemented yet.")
        for var in varibs:
            varibs.data = (1 - self._wd) * varibs.data  

def args_type(default):
    def parse_string(x):
        if default is None:
            return x
        if isinstance(default, bool):
            return bool(['False', 'True'].index(x))
        if isinstance(default, int):
            return float(x) if ('e' in x or '.' in x) else int(x)
        if isinstance(default, (list, tuple)):
            return tuple(args_type(default[0])(y) for y in x.split(','))
        return type(default)(x)
    def parse_object(x):
        if isinstance(default, (list, tuple)):
            return tuple(x)
        return x
    return lambda x: parse_string(x) if isinstance(x, str) else parse_object(x)

def static_scan(fn, inputs, start):
    """
    按时间序列逐步地对输入序列进行扫描（循环），每次用上一步的输出 last 和当前步输入调用 fn，
    再将所有中间结果堆叠成时间维度的张量。
    """
    last = start
    indices = range(inputs[0].shape[0])
    flag = True
    for index in indices:
        inp = lambda x: (_input[x] for _input in inputs)
        last = fn(last, *inp(index))
        if flag:
            if type(last) == type({}):
                outputs = {key: value.clone().unsqueeze(0) for key, value in last.items()}
            else:
                outputs = []
                for _last in last:
                    if type(_last) == type({}):
                        outputs.append({key: value.clone().unsqueeze(0) for key, value in _last.items()})
                    else:
                        outputs.append(_last.clone().unsqueeze(0))
            flag = False
        else:
            if type(last) == type({}):
                for key in last.keys():
                    outputs[key] = torch.cat([outputs[key], last[key].unsqueeze(0)], dim=0)
            else:
                for j in range(len(outputs)):
                    if type(last[j]) == type({}):
                        for key in last[j].keys():
                            outputs[j][key] = torch.cat([outputs[j][key],
                                last[j][key].unsqueeze(0)], dim=0)
                    else:
                        outputs[j] = torch.cat([outputs[j], last[j].unsqueeze(0)], dim=0)
    if type(last) == type({}):
        outputs = [outputs]
    return outputs


# Original version
#def static_scan2(fn, inputs, start, reverse=False):
#  last = start
#  outputs = [[] for _ in range(len([start] if type(start)==type({}) else start))]
#  indices = range(inputs[0].shape[0])
#  if reverse:
#    indices = reversed(indices)
#  for index in indices:
#    inp = lambda x: (_input[x] for _input in inputs)
#    last = fn(last, *inp(index))
#    [o.append(l) for o, l in zip(outputs, [last] if type(last)==type({}) else last)]
#  if reverse:
#    outputs = [list(reversed(x)) for x in outputs]
#  res = [[]] * len(outputs)
#  for i in range(len(outputs)):
#    if type(outputs[i][0]) == type({}):
#      _res = {}
#      for key in outputs[i][0].keys():
#        _res[key] = []
#        for j in range(len(outputs[i])):
#          _res[key].append(outputs[i][j][key])
#        #_res[key] = torch.stack(_res[key], 0)
#        _res[key] = faster_stack(_res[key], 0)
#    else:
#      _res = outputs[i]
#      #_res = torch.stack(_res, 0)
#      _res = faster_stack(_res, 0)
#    res[i] = _res
#  return res

class Every:
    """"
    每隔 N 步执行一次
    传入一个间隔 every；

    每当 step 达到或超过上次触发点 + every 时返回 True；

    否则返回 False。
    """
    def __init__(self, every):
        self._every = every
        self._last = None
        
    def __call__(self, step):
        if not self._every:
            return False
        if self._last is None:
            self._last = step
            return True
        if step >=self._last + self._every:
            self._last += self._every
            return True
        return False
 
class Once:
    """
    只执行一次的触发器
    """
    def __init__(self):
        self._once = True
        
    def __call__(self):
        if self._once:
            self._once = False
            return True
        return False
   
class Until:
    """
    直到某步前都为真
    """
    def __init__(self, until):
        self._until = until
        
    def __call__(self, step):
        if not self._until:
            return True
        return step < self._until
    
def schedule(string, step):
    try:
        return float(string)
    except ValueError:
        # 参数随 step 从 initial 线性变到 final，持续 duration 步
        match = re.match(r'linear\((.+),(.+),(.+)\)', string)
        if match:
            initial, final, duration = [float(group) for group in match.groups()]
            print(initial, final, duration)
            mix = torch.clip(torch.Tensor([step / duration]), 0, 1)[0]
            print(mix)
            return (1 - mix) * initial + mix * final
        # 从 0 开始线性上升到 value，持续 warmup 步。
        match = re.match(r'warmup\((.+),(.+)\)', string)
        if match:
            warmup, value = [float(group) for group in match.groups()]
            scale = torch.clip(step / warmup, 0, 1)
            return scale * value
        # 参数以指数规律从 initial 衰减至 final，halflife 表示“每 halflife 步减少一半距离”
        match = re.match(r'exp\((.+),(.+),(.+)\)', string)
        if match:
            initial, final, halflife = [float(group) for group in match.groups()]
            return (initial - final) * 0.5 ** (step / halflife) + final
        # 参数在 horizon 步内从 initial 线性变到 final，然后保持不变
        match = re.match(r'horizon\((.+),(.+),(.+)\)', string)
        if match:
            initial, final, duration = [float(group) for group in match.groups()]
            mix = torch.clip(step / duration, 0, 1)
            horizon = (1 - mix) * initial + mix * final
            return 1 - 1 / horizon
        raise NotImplementedError(string)
        
        