import atexit
from email import message
import functools
import sys
import threading
from tkinter import N
import traceback
from copy import deepcopy
from turtle import done
from typing import IO

from pandas import to_datetime
# import gym
import gymnasium as gym
import numpy as np
from PIL import Image


class DeepMindControl:
    
    def __init__(self, 
                 name, 
                 size=(64, 64), 
                 render_mode="rgb_array",
                 render_kwargs = None,
                 camera=None,
        ):
        """
        Initialize the DeepMindControl wrapper using shimmy and gymnasium.

        Args:
            name (str): The name of the dm_control environment (e.g., "dm_control/acrobot-swingup_sparse-v0").
            size (tuple): The size of the rendered image (width, height).
            camera (int): The camera ID for rendering (optional).
        """
        self._env = gym.make(name, render_mode=render_mode, render_kwargs={'width': size[0], 'height': size[1]})
        self._size = size
        self._camera = camera
    
    @property
    def observation_space(self):
        """
        Return the observation space of the environment.
        """
        spaces = deepcopy(self._env.observation_space)
        spaces['image'] = gym.spaces.Box(
            0, 255, self._size + (3,), dtype=np.uint8)
        return spaces

    @property
    def action_space(self):
        """
        Return the action space of the environment.
        """
        return self._env.action_space

    def step(self, action):
        """
        Take a step in the environment.

        Args:
            action: The action to take.

        Returns:
            A tuple (obs, reward, done, truncated, info) as per gymnasium's step method.
        """
        obs, reward, terminated, truncated, info = self._env.step(action)
        obs['image'] = self.render()
        done = terminated or truncated
        info = {'discount': np.array(info.get('timestep.discount', 1.0), dtype=np.float32)}
        return obs, reward, done, info

    def reset(self, *, seed=None, options=None):
        """
        Reset the environment.

        Args:
            seed (int, optional): The random seed for resetting the environment.
            options (dict, optional): Additional options for resetting.

        Returns:
            A tuple (obs, info) as per gymnasium's reset method.
        """
        obs, info = self._env.reset(seed=seed, options=options)
        obs['image'] = self.render()
        info = {'discount': np.array(info.get('timestep.discount', 1.0), dtype=np.float32)}
        print("Environment reset.", obs)
        return obs, info

    def render(self, *args, **kwargs):
        """
        Render the environment.

        Returns:
            The rendered image as an RGB array.
        """
        return self._env.render()

    def close(self):
        """
        Close the environment.
        """
        self._env.close()
        
        
        
class Collect:
    """
    ### **3. `Collect` 类**
    `Collect` 类是一个数据收集包装器，用于记录强化学习过程中生成的轨迹数据。它的功能包括：
    - **记录每一步的状态、动作、奖励和折扣因子**。
    - **在回合结束时，调用回调函数（`callbacks`）处理完整的轨迹数据**。
    - **支持将数据转换为指定的数值精度（如 `float32` 或 `float64`）**。

    #### **主要方法**
    - `step(action)`：执行动作，记录当前步的状态、动作、奖励等信息。如果回合结束，调用回调函数。
    - `reset()`：重置环境并初始化新的轨迹。
    """
    def __init__(self, env, callbacks=None, precision=32):
        self._env = env
        self._callbacks = callbacks or ()
        self._precision = precision 
        self._episode = None
        
    def __getattr__(self, name):
        return getattr(self._env, name)

    def step(self, action):
        obs, reward, terminated, truncated, info = self._env.step(action)
        obs = {k: self._convert(v) for k, v in obs.items()}
        done = terminated or truncated
        transition = obs.copy()
        transition['action'] = action
        transition['reward'] = reward
        transition['discount'] = info.get('discount', np.array(1 - float(done)))
        self._episode.append(transition)
        if done:
            episode = {k: [t[k] for t in self._episode] for k in self._episode[0]}
            episode = {k: self._convert(v) for k, v in episode.items()}
            info['episode'] = episode
            for callback in self._callbacks:
                callback(episode)
        return obs, reward, done, info
    
    def reset(self):
        obs, info = self._env.reset()
        transition = obs.copy()
        transition['action'] = np.zeros(self._env.action_space.shape)
        transition['reward'] = 0.0
        transition['discount'] = 1.0
        self._episode = [transition]
        return obs, info
        
    def _convert(self, value):
        value = np.array(value)
        if np.issubdtype(value.dtype, np.floating):
            dtype = {16: np.float16, 32: np.float32, 64: np.float64}[self._precision]
        elif np.issubdtype(value.dtype, np.signedinteger):
            dtype = {16: np.int16, 32: np.int32, 64: np.int64}[self._precision]
        elif np.issubdtype(value.dtype, np.uint8):
            dtype = np.uint8
        else:
            raise NotImplementedError(value.dtype)
        return value.astype(dtype)
    
    
class TimeLimit:
    
    def __init__(self, env, duration):
        self._env = env
        self._duration = duration
        self._elapsed_steps = None
    
    def __getattr__(self, name):
        return getattr(self._env, name)
    
    def step(self, action):
        assert self._elapsed_steps is not None, "Must reset environment."
        obs, reward, terminated, truncated, info = self._env.step(action)
        done = terminated or truncated
        self._elapsed_steps += 1
        if self._elapsed_steps >= self._duration:
            truncated = True
            if 'discount' not in info:
                info['discount'] = np.array(1.0).astype(np.float32)
            self._elapsed_steps = None
            
        return obs, reward, done, info
    
    def reset(self):
        self._elapsed_steps = 0
        return self._env.reset()
    
    
class ActionRepeat:
    
  def __init__(self, env, amount):
    self._env = env
    self._amount = amount
        
    def __getattr__(self, name):
        return getattr(self._env, name)
    
    def step(self, action):
        done = False
        total_reward = 0.0
        current_step = 0
        while current_step < self._amount and not done:
            obs, reward, terminated, truncated, info = self._env.step(action)
            done = terminated or truncated
            total_reward += reward
            current_step += 1
        return obs, total_reward, done, info
    
    
class NormalizeActions:
    
    def __init__(self, env):
        self._env = env
        self._mask = np.logical_and(
            np.isfinite(env.action_space.low),
            np.isfinite(env.action_space.high))
        self._low = np.where(self._mask, env.action_space.low, -1)
        self._high = np.where(self._mask, env.action_space.high, 1)
        
        
    def __getattr__(self, name):
        return getattr(self._env, name)
    
    @property
    def action_space(self):
        low = np.where(self._mask, -np.ones_like(self._low), self._low)
        high = np.where(self._mask, np.ones_like(self._low), self._high)
        return gym.spaces.Box(low, high, dtype=np.float32)
    
    def step(self, action):
        original = (action + 1) / 2 * (self._high - self._low) + self._low
        original = np.where(self._mask, original, action)
        return self._env.step(original)
    
class ObsDict:

  def __init__(self, env, key='obs'):
    self._env = env
    self._key = key

  def __getattr__(self, name):
    return getattr(self._env, name)

  @property
  def observation_space(self):
    spaces = {self._key: self._env.observation_space}
    return gym.spaces.Dict(spaces)

  @property
  def action_space(self):
    return self._env.action_space

  def step(self, action):
    obs, reward, terminated, truncated, info = self._env.step(action)
    done = terminated or truncated
    obs = {self._key: np.array(obs)}
    return obs, reward, done, info

  def reset(self):
    obs, info = self._env.reset()
    obs = {self._key: np.array(obs)}
    return obs, info

class OneHotAction:
    
    def __init__(self, env):
        assert isinstance(env.action_space, gym.spaces.Discrete)
        self._env = env
        
    def __getattr__(self, name):
        return getattr(self._env, name)
    
    @property
    def action_space(self):
        shape = (self._env.action_space.n,)
        space = gym.spaces.Box(low=0, high=1, shape=shape, dtype=np.float32)
        space.sample = self._sample_action
        return space   
    
    def step(self, action):
        index = np.argmax(action).astype(int)
        reference = np.zeros_like(action)
        reference[index] = 1
        if not np.allclose(reference, action):
            raise ValueError(f'Invalid one-hot action:\n{action}')
        return self._env.step(index)

    def reset(self):
        return self._env.reset()

    def _sample_action(self):
        actions = self._env.action_space.n
        index = self._random.randint(0, actions)
        reference = np.zeros(actions, dtype=np.float32)
        reference[index] = 1.0
        return reference
    
    
class RewardObs:
    
    def __init__(self, env):
        self._env = env
        
    def __getattr__(self, name):
        return getattr(self._env, name)
    
    @property
    def observation_space(self):
        spaces = deepcopy(self._env.observation_space.spaces)
        assert 'reward' not in spaces
        spaces['reward'] = gym.spaces.Box(-np.inf, np.inf, dtype=np.float32)
        return gym.spaces.Dict(spaces)
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self._env.step(action)
        done = terminated or truncated
        obs['reward'] = reward
        return obs, reward, done, info
    
    def reset(self):
        obs, info = self._env.reset()
        obs['reward'] = 0.0
        return obs, info
    
    
class Async:
    _ACCESS = 1
    _CALL = 2
    _RESULT = 3
    _EXCEPTION = 4
    _CLOSE = 5
    
    def __init__(self, ctor, strategy='process'):
        self.strategy = strategy
        if strategy == 'none':
            self._env = ctor()
        elif strategy == 'thread':
            import multiprocessing.dummy as mp
        elif strategy == 'process':
            import multiprocessing as mp
        else:
            raise NotImplementedError(strategy)
        if strategy != 'none':
            self._conn, conn = mp.Pipe()
            self._process = mp.Process(target=self._worker, args=(ctor, conn))
            atexit.register(self.close)
            self._process.start()
        self._obs_space = None
        self._action_space = None   
        
    @property
    def observation_space(self):
        if not self._obs_space:
            self._obs_space = self.__getattr__('observation_space')
        return self._obs_space
    @property
    def action_space(self):
        if not self._action_space:
            self._action_space = self.__getattr__('action_space')
        return self._action_space
    
    def __getattr__(self, name):
        if self._strategy == 'none':
            return getattr(self._env, name)
        self._conn.send((self._ACCESS, name))
        return self._receive()
    
    def call(self, name, *args, **kwargs):
        blocking = kwargs.pop('blocking', True)
        if self.strategy == 'none':
            return functools.partial(getattr(self._env, name), *args, **kwargs)
        payload = name, args, kwargs
        self._conn.send((self._CALL, payload))
        promise = self._receive
        return promise() if blocking else promise
        
    def close(self):
        if self.strategy == 'none':
            try:
                self._env.close()
            except AttributeError:
                pass
            return
        try:
            self._conn.send((self._CLOSE, None))
            self._conn.close()
        except IOError:
            # The connection was already closed.
            pass
        self._process.join()
        
    def _receive(self):
        try:
            message, payload = self._conn.recv()
        except ConnectionResetError:
            raise RuntimeError('Environment process has crashed.')
        # Re-raise exceptions in the main process.
        if message == self._EXCEPTION:
            stacktrace = payload
            raise Exception(stacktrace)
        if message == self._RESULT:
            return payload
        raise KeyError(f'Received message of unexpected type {message}')
        
    def _worker(self, ctor, conn):
        try:
            env = ctor()
            while True:
                try:
                    # Only block for short times to have keybord exceptions be raised
                    if not conn.poll(0.1):
                        continue
                    message, playload = conn.recv()
                except (EOFError, KeyboardInterrupt):
                    break
                if message == self._ACCESS:
                    name = playload
                    result = getattr(env, name)
                    conn.send((self._RESULT, result))
                    continue
                if message == self._CALL:
                    name, args, kwargs = playload
                    try:
                        result = getattr(env, name)(*args, **kwargs)
                        conn.send((self._RESULT, result))
                    except Exception as e:
                        tb = traceback.format_exc()
                        conn.send((self._EXCEPTION, (e, tb)))
                    continue
                if message == self._CLOSE:
                    assert playload is None
                    break
                raise KeyError(f'Received message of unknown type {message}')
        except Exception:
            stacktrace = ''.join(traceback.format_exception(*sys.exc_info()))
            print(f'Error in environment process: {stacktrace}')
            conn.send((self._EXCEPTION, stacktrace))
        conn.close()
                            
    