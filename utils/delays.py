import numpy as np
import random as rnd
from gym import Wrapper, spaces
import copy
from .various import *


class DelayWrapper(Wrapper):
    # def __init__(self, env, delay=0, stochastic_delays=False, p_delay=0.70, max_delay=50, enforce=False):
    def __init__(self, env, delay=3, without_SEM = False):
        super(DelayWrapper, self).__init__(env)
        # 硬延迟
        self.without_SEM = without_SEM
        # Delay Process initialization
        self.delay = ConstantDelay(delay)
        # Create State and Observation Space    构造最后一个可观察到的状态和扩展状态空间
        self.state_space = self.observation_space   # 原始的self.observation_space改为self.state_space（基准状态空间）了，self.observation_space变为延迟环境下的观测空间。
        #好连续动作空间下，构造stored_actions
        high = np.tile(self.action_space.high, self.delay.max)
        low = np.tile(self.action_space.low, self.delay.max)
        shape = [self.delay.max*i for i in self.action_space.shape]
        dtype = self.action_space.dtype
        stored_actions = spaces.Box(low=low, high=high, shape=shape, dtype=dtype)
        # 构造的扩展状态
        self.observation_space = spaces.Dict({'last_obs': copy.deepcopy(self.observation_space), 'stored_actions': stored_actions,}) #构造的由最后一个可观察状态和后续动作组成的扩展状态空间。
        '''self.observation_space就是构造的延迟下的扩展状态'''
        # Delay Variables initialization
        self._hidden_obs = None
        self._reward_stock = None
        self._operation_cost_stock = None
        self.extended_obs = None
    def reset(self, **kwargs):
        # Reset the underlying Environment
        obs = self.env.reset(**kwargs)  #无延迟环境下重置的状态
        # Reset the Delay Process
        self.delay.reset()
        # Prepare the first Extended State by acting randomly until it is complete:
        # 1. Reset all Variables    # 构建了三个延迟发生下的空变量,self._hidden_obs存放最后一个观察状态，self.extended_obs时扩展的部分，存放的是动作序列。
        self._hidden_obs = [0 for _ in range(self.delay.current)]   #self._hidden_obs就是构造的延迟窗口内看不见的状态，把这些状态存进来了，延迟环境下看不到了。
        self.extended_obs = [0 for _ in range(self.delay.current+1)]    #+1指的是第一个元素为状态，后面是d个动作。
        self._reward_stock = np.array([0 for _ in range(self.delay.current)])
        self._operation_cost_stock = np.array([0 for _ in range(self.delay.current)])
        # 2. The state in the first Extended State is the reset state of the Environment
        self._hidden_obs.append(obs)    #底层无延迟环境一天开始时重置得到的初始状态
        self.extended_obs[0] = self._hidden_obs[-1] #得到的初始状态作为扩展状态第一个元素。
        # 3. Sample and Execute action to fill the rest of the Extended State
        obs_before_start = self.delay.current   #对延迟窗口内计算，得到扩展状态。
        while obs_before_start > 0:
            # 3a. Sample and Execute current action
            action = self.action_space.sample()
            _, _, done, info, _ = self.step(action)
            # 3b. If the Environment happen to fail before the first Extended State is built, notify it
            if done:
                logger.warn("The environment failed before delay timesteps.")
                return self.reset()
            obs_before_start -= info[0]
        return self.extended_obs[0], np.array(self.extended_obs[1:])
        # return self.extended_obs[0], self.extended_obs[1:]

    def step(self, action):     #这里是核心！！！
        # Execute the Action in the underlying environment
        obs, reward, done, info, operation_cost = self.env.step(action) # 正常无延迟环境, info is current state, obs is next state
        # Sample new delay
        _, n_obs = self.delay.sample()  #n_obs=1，从下面可以理解就是用的最后“1”个可观察到的状态，而不是用的最后“X”个，所以为1。
        # Get current state
        self._hidden_obs.append(obs)    #这里是核心！！！往状态缓冲区加入无延迟下的状态
        # Update extended state and hidden variables 这部分较复杂。
        if self.without_SEM:
            action=np.array([0 for _ in range(get_space_dim(self.action_space))])
        else:
            action=action
        self.extended_obs.append(action)  # 将延迟窗口内的历史动作存入扩展状态缓冲区
        hidden_output = None
        if n_obs > 0:
            self.extended_obs[0] = self._hidden_obs[n_obs]  #每次都将“最后一个”可观察状态存进来
            del self.extended_obs[1:(1+n_obs)]              #删除“过时的”第一个动作。
            hidden_output = np.array(self._hidden_obs[1:(1+n_obs)]) #延迟发生后的第一个看不到的状态可以看到了！“重获新生”
            del self._hidden_obs[:n_obs]                    #“重获新生”的状态可以删了，因为状态已经可以观察到了，不是隐藏的了，是最后一个可观察到的状态了。
        # Update the reward array and determine current reward output
        self._reward_stock = np.append(self._reward_stock, reward)  #将 reward 的值追加到 self._reward_stock 数组的末尾，所以状态延迟多少观察到等于奖励也延迟多少收集到。
        self._operation_cost_stock = np.append(self._operation_cost_stock, operation_cost)
        if done:
            reward_output = self._reward_stock
            operation_cost_output = self._operation_cost_stock
            # reward_output = self._reward_stock # -> in this case, the sum is to be done in the algorithm
        else:
            reward_output = self._reward_stock[:n_obs]  #延迟发生后的第一个收集不到的奖励可以收集了！“重获新生”
            operation_cost_output = self._operation_cost_stock[:n_obs]
        self._reward_stock = np.delete(self._reward_stock, range(n_obs))    #“重获新生”的奖励可以删了，因为奖励已经可以收集到了，不是最后一个可收集到的奖励了。  self._reward_stock 中索引为 0 到 n_obs - 1 的元素会被删除。
        self._operation_cost_stock = np.delete(self._operation_cost_stock, range(n_obs))
        # Shaping the output    #以包含最后一个可观察状态和后续一系列动作的两个元素输出
        # output = (self.extended_obs[0], np.array(self.extended_obs[1:]))
        output = (self.extended_obs[0], np.array(self.extended_obs[1:], dtype=object))  #“重获新生”的状态作为了最后一个可观察到的状态
        return output, reward_output, done, (n_obs, hidden_output), operation_cost_output  #output始终为最后一个可观察状态+延迟窗口的历史动作构成，reward_output就是最后一个可收集到的奖励（延迟收集到的奖励），hidden_output始终为最后一个可观察到的状态！




class JumpProcess:
    def __init__(self, init, max_value=50):
        # 恒延迟下下面三个值都为args.delay。
        self.current = init
        self.init = init
        self.max = max_value
    def sample(self):
        raise NotImplementedError
    def reset(self):
        self.current = self.init


class ConstantDelay(JumpProcess):
    def __init__(self, init):
        super().__init__(init, max_value=init)
    def sample(self):
        return self.current, 1


class NormedPositiveCompoundBernoulliProcess(JumpProcess):
    def __init__(self, p, init=1, max_value=50):
        """
        A compound Bernoulli process which is forced positive by normalizing
        probabilities. The process is built as follows:
            Y_t = sum_{i=0}^t (Z_i)
        where (Z_i) are such that:
            p( Z_t=a | Y_t=b ) = 1/C . (1-p)p^(1-a), for a \in [-b,1]
                                it is 0 otherwise.

        Arguments:
            p (float): the probability of a downard jump of size one
                    before normalization
            init (int): the initial value of the series
        """
        super().__init__(init, max_value)
        self.p = p
        self.series = [init]
        
    def sample(self):
        C = 1 - self.p**(self.current+1)
        u = rnd.random()
        jump = 1-int(np.log(1-C*u)/np.log(self.p))
        self.current = self.current+jump
        if self.current > self.max:
            self.current = self.max
            n_obs = 1
        else:
            n_obs = 1-jump
        self.series.append(self.current)
        return self.current, n_obs
        

class PositiveCompoundBernoulliProcess(JumpProcess):
    def __init__(self, p, init=1, max_value=50):
        """
        A compound Bernoulli process which is forced positive by truncation of the 
        negative probabilities. The process is built as follows:
            Y_t = sum_{i=0}^t (Z_i)
        where (Z_i) are such that:
            p( Z_t=a | Y_t=b ) = (1-p)p^(1-a), for a \in [-b+1,1]
                                (1-p)p^(b+1) + p^(b+2) for a=-b

        Arguments:
            p (float): the probability of a downard jump of size one
                    before normalization
            init (int): the initial value of the series
        """
        super().__init__(init, max_value)
        self.p = p
        self.series = [init]
    def sample(self):
        u = rnd.random()
        jump = 1-int(np.log(1-u)/np.log(self.p))
        jump = max(jump, -self.current+1)
        self.current = min(self.current+jump, self.max)
        if self.current > self.max - 1:
            self.current = self.max - 1
            n_obs = 1
        else:
            n_obs = 1-jump
        self.series.append(self.current)
        return self.current, n_obs



