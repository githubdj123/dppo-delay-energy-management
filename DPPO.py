from sklearn.metrics.cluster import entropy
from torch import nn
import os
import datetime
import torch
import numpy as np
from torch.nn import functional as F
import copy
from torch import optim
import math
from gym.spaces.dict import Dict
from gym.spaces.discrete import Discrete
from functools import reduce
import operator
import torch
from torch.nn import MSELoss, L1Loss
from datetime import datetime as dt
from datetime import timedelta
from torch.distributions.normal import Normal
from numpy.core.numeric import greater_equal, equal
from torch.optim import Adam


class DPPO_agent:
    def __init__(self, args, env, seed):
        self.args = args
        self.env = env
        self.seed = seed
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        self.env.action_space.seed(seed)

        self.ac_net = mlp_net(args.hidden_dim, env.action_space.shape[0], args.mid_dim)
        self.intrinsic_net = mlp_inv_net(args.hidden_dim, args.mid_dim)
        self.old_ac_net = copy.deepcopy(self.ac_net)

        self.encoder = BeliefModuleDeter(state_space=self.env.state_space, action_space=self.env.action_space, encoder_dim=args.enc_dim,
                                         encoder_heads=args.enc_heads, encoder_ff_hid=args.enc_ff, encoder_layers=args.enc_l, hidden_size=args.hidden_size,
                                         num_layers=args.n_layers, hidden_dim=args.hidden_dim, dropout=0.0, rescaling=args.enc_rescaling, causal=args.enc_causal,
                                         conv=args.convolutions, lstm=args.lstm, only_last_belief=args.only_last_belief, pred_to_pi=args.enc_pred_to_pi)

        self.state_dim = get_space_dim(self.env.state_space)
        self.obs_dim = get_space_dim(self.env.observation_space)
        self.pred_buf = PredBuffer(self.state_dim, self.obs_dim, args.size_pred_buf, args.batch_size_pred, args.delay)

        if args.cuda:  #没发挥效果
            self.ac_net.cuda()
            self.intrinsic_net.cuda()
            self.old_ac_net.cuda()

        self.ac_optimizer = optim.Adam(self.ac_net.parameters(), args.ac_lr, eps=args.eps)
        self.intrinsic_optimizer = optim.Adam(self.intrinsic_net.parameters(), args.intrinsic_lr, eps=args.eps)
        self.enc_optimizer = optim.Adam(self.encoder.parameters(), lr=args.enc_lr, eps=args.eps)

        self.ENCLoss = MSELoss(reduction='mean')
        self.state_optims = None
        #result
        self.episode_rewards = []
        self.episode_costs = []
        self.encoder_losses = []
        self.policy_losses = []
        self.value_losses = []
        self.entropy_losses = []
        self.elapsed_time = timedelta(0)
        self.timings = []

    def train(self, args, seed):
        start_time = dt.now()
        o, ep_ret, ep_len, ep_cost = self.env.reset(), 0, 0, 0  # 还是从step=0初始的状态，不过这里的o是增广状态
        o = format_o(o)

        stop_belief_training = False

        for epoch in range(1, args.epochs + 1):
            if epoch < args.pretrain_epochs:
                pretrain = True
            else:
                pretrain = False
            if epoch > args.epochs_belief_training:
                stop_belief_training = True

            ep_rewards = [] #episode回合奖励，输出的就是它！！！
            ep_lengths = []
            ep_costs = []
            episode = 0

            mb_obs=[]
            mb_actions=[]
            mb_dones=[]
            mb_values_mix=[]
            mb_values_ex=[]
            mb_obs_=[]
            mb_rewards_ex=[]

            for t in range(args.steps_per_epoch-args.delay):   # 每个epoch下step数，（t）或max_epoch_steps要设置的比底层无延迟每个epoch包含的step数稍微大些。
                with torch.no_grad():
                    'idea1'
                    enc_obs = self.encoder(o.unsqueeze(dim=0)).detach()
                    mean,sigma, v_mix = self.ac_net(enc_obs)
                    _, v_ex = self.intrinsic_net(enc_obs)
                    pi=Normal(mean,sigma)
                    action = select_actions(pi)
                    logp = log_prob_from_distribution(pi, action)
                    a = np.array(action)

                mb_obs.append(enc_obs.cpu().numpy())
                mb_actions.append(action.cpu().numpy())
                mb_values_mix.append(v_mix.detach().cpu().numpy().squeeze())
                mb_values_ex.append(v_ex.detach().cpu().numpy().squeeze())

                next_o, r, d, info, cost = self.env.step(a.reshape(-1))
                next_o = format_o(next_o)
                ep_ret += np.sum(r)
                ep_len += 1
                ep_cost += np.sum(cost)

                # self.pred_buf.store(o, a, np.sum(r), v_mix, not d, info, np.array(logp), episode, pretrain=pretrain)
                self.pred_buf.store(o, info[1])
                o = next_o

                mb_dones.append(np.array([d]))
                enc_obs_ = self.encoder(o.unsqueeze(dim=0)).detach()
                mb_obs_.append(enc_obs_.cpu().numpy())
                mb_rewards_ex.append(np.array([np.sum(r)]))


                terminal = d
                epoch_ended = t == args.steps_per_epoch - 1

                if terminal or epoch_ended:

                    if terminal:
                        ep_rewards.append(ep_ret)
                        ep_lengths.append(ep_len)
                        ep_costs.append(ep_cost)

                        mb_obs_ = np.asarray(mb_obs_, dtype=np.float32)
                        mb_obs_ = mb_obs_.swapaxes(0, 1).reshape(args.steps_per_epoch-args.delay, enc_obs.squeeze(dim=0).shape[0])
                        mb_obs = np.asarray(mb_obs, dtype=np.float32)
                        mb_obs = mb_obs.swapaxes(0, 1).reshape(args.steps_per_epoch-args.delay, enc_obs.squeeze(dim=0).shape[0])
                        mb_rewards_ex = np.asarray(mb_rewards_ex, dtype=np.float32)
                        mb_actions = np.asarray(mb_actions, dtype=np.float32)
                        mb_dones = np.asarray(mb_dones, dtype=bool)
                        mb_values_mix = np.asarray(mb_values_mix, dtype=np.float32)
                        mb_values_ex = np.asarray(mb_values_ex, dtype=np.float32)
                        mb_rewards_in = compute_rewards(self.intrinsic_net, mb_obs, mb_obs_)
                        mb_values_mix = np.expand_dims(mb_values_mix, 1)
                        mb_values_ex = np.expand_dims(mb_values_ex, 1)

                        with torch.no_grad():
                            enc_obs = self.encoder(o.unsqueeze(dim=0)).detach()
                            _,_, last_values_mix = self.ac_net(enc_obs)
                            last_values_mix = last_values_mix.detach().cpu().numpy().squeeze()
                            _, last_values_ex = self.intrinsic_net(enc_obs)
                            last_values_ex = last_values_ex.detach().cpu().numpy().squeeze()

                        mb_values_mix_next = np.zeros_like(mb_values_mix)
                        mb_values_mix_next[:-1] = mb_values_mix[1:] * (1.0 - mb_dones[1:])
                        mb_values_mix_next[-1] = last_values_mix * (1 - np.array([d]))
                        td_mix = args.gamma * mb_values_mix_next - mb_values_mix
                        mb_advs_mix = np.zeros_like(mb_rewards_ex)
                        mb_advs_ex = np.zeros_like(mb_rewards_ex)
                        mb_rewards_mix = self.args.r_ext_coef * mb_rewards_ex + self.args.r_in_coef * mb_rewards_in
                        lastgaelam_mix, lastgaelam_ex = 0, 0

                        for t in reversed(range(args.steps_per_epoch-args.delay)):
                            if t == args.steps_per_epoch-args.delay - 1:
                                nextnonterminal = 1.0 - np.array([d])
                                nextvalues_mix = last_values_mix
                                nextvalues_ex = last_values_ex
                            else:
                                nextnonterminal = 1.0 - mb_dones[t + 1]
                                nextvalues_mix = mb_values_mix[t + 1]
                                nextvalues_ex = mb_values_ex[t + 1]
                            delta_mix = mb_rewards_mix[t] + args.gamma * nextvalues_mix * nextnonterminal - mb_values_mix[t]
                            delta_ex = mb_rewards_ex[t] + args.gamma * nextvalues_ex * nextnonterminal - mb_values_ex[t]
                            mb_advs_mix[t] = lastgaelam_mix = delta_mix + args.gamma * args.tau * nextnonterminal * lastgaelam_mix
                            mb_advs_ex[t] = lastgaelam_ex = delta_ex + args.gamma * args.tau * nextnonterminal * lastgaelam_ex

                        mb_returns_mix = mb_advs_mix + mb_values_mix
                        mb_returns_ex = mb_advs_ex + mb_values_ex
                        mb_rewards_ex = mb_rewards_ex.swapaxes(0, 1).flatten()
                        mb_rewards_in = mb_rewards_in.swapaxes(0, 1).flatten()
                        td_mix = td_mix.swapaxes(0, 1).flatten()
                        mb_dones = mb_dones.swapaxes(0, 1).flatten()
                        mb_values_mix = mb_values_mix.swapaxes(0, 1).flatten()

                        self.old_ac_net.load_state_dict(self.ac_net.state_dict())

                    o, ep_ret, ep_len, ep_cost = self.env.reset(), 0, 0, 0
                    o = format_o(o)
                    episode += 1
            # 计算encoder_loss
            encoder_loss = self.update_encoder(pretrain=pretrain, stop_belief_training=stop_belief_training)
            # 计算ac_loss
            policy_loss, value_loss, entropy_loss = self.update_ac_net(mb_obs, mb_actions, mb_returns_mix, mb_returns_ex, mb_advs_mix, mb_advs_ex, mb_rewards_in, mb_rewards_ex, td_mix, mb_dones, mb_values_mix, mb_obs_)

            self.elapsed_time = dt.now() - start_time
            self.episode_rewards.append(np.average(ep_rewards))
            self.episode_costs.append(np.average(ep_costs))
            self.encoder_losses.append(encoder_loss)
            self.policy_losses.append(policy_loss)
            self.value_losses.append(value_loss)
            self.entropy_losses.append(entropy_loss)
            self.timings.append(self.elapsed_time)
            print_update(seed, epoch, self.episode_rewards, self.episode_costs, self.encoder_losses, self.policy_losses, self.value_losses, self.entropy_losses, self.elapsed_time, self.timings)
        return self.episode_rewards, self.episode_costs

    def update_encoder(self, pretrain=False, stop_belief_training=False):
        if pretrain:
            enc_loss = self.update_enc()
            self.encoder_losses.append(enc_loss)
        else:
            enc_loss = np.nan
        return enc_loss
    def update_enc(self):
        loss_enc = None
        self.encoder.train()    #将名为 enc 的模型（或模型的一部分）设置为训练模式。这通常用于神经网络模型，其中模型可能包含多个子模块或组件，每个组件都可以独立设置为训练模式或评估模式。
        for i in range(self.args.train_enc_iters):   #train_enc_iters：每个epoch更新编码器的迭代次数。
            self.enc_optimizer.zero_grad()
            extended_states, hidden_states, mask = self.pred_buf.get_pred_data() #得到buf的真实状态值和实际扩展状态观测值数据。
            data = dict(extended_states = torch.as_tensor(extended_states, dtype=torch.float32), hidden_states=torch.as_tensor(hidden_states, dtype=torch.float32), mask=mask)
            loss_enc = self.compute_loss(data)
            loss_enc.backward(retain_graph=True)
            self.enc_optimizer.step()
        self.encoder.eval()  #进入模型测试模式
        return loss_enc.detach().item()
    def compute_loss(self, data):
        """Compute the loss of the belief module for deterministic env."""
        obs, states, mask = data['extended_states'], data['hidden_states'], data['mask']
        preds = self.encoder.predict(obs)  # 编码-得到预测值
        return self.ENCLoss(preds, states)


    def update_ac_net(self, obs, actions, returns_mix, returns_ex, advantages_mix, advantages_ex, rewards_in, rewards_ex, td_mix, dones, values_mix, obs_):
        inds = np.arange(obs.shape[0])
        nbatch_size = 3    #IndexError: index 1 is out of bounds for axis 0 with size 1 这种问题玄学，出在nbatch_size的大小上，可设置成3,20,10会报错。
        nbatch_train = obs.shape[0] // nbatch_size
        for _ in range(self.args.epochs):   #这里需要更新那么多次吗？
            np.random.shuffle(inds) #随机打乱inds序列
            for start in range(0, obs.shape[0], nbatch_train):
                end = start + nbatch_train
                mbinds = inds[start:end]
                coef_mat = np.zeros((nbatch_train, obs.shape[0]), dtype=np.float32)
                for i in range(nbatch_train):
                    coef = 1.0
                    a=mbinds[i]
                    b=obs.shape[0]
                    for j in range(mbinds[i], obs.shape[0]):
                        c=mbinds[i]
                        d=dones[j]
                        e=j % (self.args.steps_per_epoch-self.args.delay) == 0

                        if j > mbinds[i] and (dones[j] or j % (self.args.steps_per_epoch-self.args.delay) == 0):
                            break
                        coef_mat[i][j] = coef
                        '这里体现顶会公式7的gamma'
                        coef *= self.args.gamma * self.args.tau

                obs_tensor = torch.tensor(obs, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu')
                actions_tensor = torch.tensor(actions, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu')
                r_in_tensor = compute_rewards(self.intrinsic_net, obs, obs_, requires_grad=True)
                r_ex_tensor = torch.tensor(rewards_ex, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu').unsqueeze(-1)
                td_mix_tensor = torch.tensor(td_mix, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu').unsqueeze(-1)
                coef_mat_tensor = torch.tensor(coef_mat, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu')
                '下面这行的r_in_tensor就是额外加的创新点,从而影响delta_mix，进而影响adv_mix'
                delta_mix = self.args.r_in_coef*r_in_tensor   +   self.args.r_ext_coef*r_ex_tensor   +   td_mix_tensor
                adv_mix = torch.matmul(coef_mat_tensor, delta_mix)

                mb_obs = obs[mbinds]
                mb_actions = actions[mbinds]
                mb_values_mix = values_mix[mbinds]
                mb_advs_ex = advantages_ex[mbinds]
                mb_returns_ex = returns_ex[mbinds]

                mb_obs = torch.tensor(mb_obs, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu')
                mb_actions = torch.tensor(mb_actions, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu')
                mb_values_mix = torch.tensor(mb_values_mix, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu').unsqueeze(1)
                mb_advs_ex = torch.tensor(mb_advs_ex, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu').unsqueeze(1)
                mb_returns_ex = torch.tensor(mb_returns_ex, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu').unsqueeze(1)

                '1. 计算 net 的 loss'
                '计算 value_loss'
                returns_mix = adv_mix + mb_values_mix
                adv_mix = (adv_mix - adv_mix.mean().detach()) / (adv_mix.std().detach() + 1e-8)
                mean,sigma, mb_values = self.ac_net(mb_obs)
                # value_loss = (returns_mix - mb_values).pow(2).mean()
                value_loss = (returns_mix - mb_values).mean()

                pis=Normal(mean,sigma)
                '计算 policy_loss'
                with torch.no_grad():
                    old_mean, old_sigma, _  = self.old_ac_net(mb_obs)
                    old_pis = Normal(old_mean, old_sigma)
                    old_log_prob, _ = evaluate_actions(old_pis, mb_actions)
                    old_log_prob = old_log_prob.detach()
                '计算 ent_loss'
                log_prob, ent_loss = evaluate_actions(pis, mb_actions)
                prob_ratio = torch.exp(log_prob - old_log_prob)
                surr1 = prob_ratio * adv_mix
                surr2 = torch.clamp(prob_ratio, 1 - self.args.clip, 1 + self.args.clip) * adv_mix
                policy_loss = -torch.min(surr1, surr2).mean()
                '''计算 total_loss'''
                total_loss = policy_loss + self.args.vloss_coef * value_loss - ent_loss * self.args.ent_coef

                '2. 停止 net和intrinsic_net 梯度'
                self.ac_optimizer.zero_grad()
                self.intrinsic_optimizer.zero_grad()
                grads = torch.autograd.grad(total_loss, self.ac_net.parameters(), create_graph=True)
                net_new = copy.deepcopy(self.ac_net)  # 只是引入一个策略net，为了下文凑成in_policy_loss

                '2.1 利用梯度更新 net 参数'
                for (_, param), grad in zip(self.ac_net.named_parameters(), grads):
                    if param.grad is None:
                        param.grad = torch.zeros_like(param.data)
                        param.grad.data.copy_(grad.data)
                    else:
                        param.grad.data.copy_(grad.data)
                self.ac_optimizer.step()

                '2.2 利用梯度更新 net_new中的state：动量，平方梯度。 Cte论文中的AGAE？'
                if self.state_optims is None:
                    self.state_optims = self.ac_optimizer.state_dict()['state'].values()  # 提取 state 字典的所有值（即每个参数的优化状态信息）。这些值通常是一个字典，包含该参数的优化状态（如动量、平方梯度等）。
                    self.init_optim = True
                beta1, beta2 = 0.9, 0.999
                for (_, param), grad, state_optim in zip(net_new.named_parameters(), grads, self.state_optims):
                    if self.init_optim:
                        exp_avg = torch.zeros_like(param)  # Adam 优化器中的第一个矩估计（动量项）。
                        exp_avg_sq = torch.zeros_like(param)  # Adam 优化器中的第二个矩估计（平方梯度的指数移动平均）。
                    else:
                        exp_avg = state_optim['exp_avg'].clone()
                        exp_avg_sq = state_optim['exp_avg_sq'].clone()
                    bias_corr1 = 1 - beta1 ** state_optim['step']
                    bias_corr2 = 1 - beta2 ** state_optim['step']
                    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)  # 更新的代码
                    exp_avg_sq.mul_(beta2).addcmul_(grad.detach(), grad.detach(), value=1 - beta2)  # 更新的代码
                    step_size = self.args.lr / bias_corr1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_corr2)).add_(self.args.eps)
                    param.requires_grad = False
                    param.addcdiv_(exp_avg, denom, value=-step_size)  # 更新的代码
                    # exp_avg.mul_(beta1).add_(1 - beta1, grad)       #过时的代码
                    # exp_avg_sq.mul_(beta2).addcmul_(1 - beta2, grad.detach(), grad.detach())    #过时的代码
                    # param.addcdiv_(-step_size, exp_avg, denom)        #过时的代码

                self.init_optim = False
                self.state_optims = self.ac_optimizer.state_dict()['state'].values()
                # 计算 in_policy_loss
                mb_advs_ex = (mb_advs_ex - mb_advs_ex.mean()) / (mb_advs_ex.std() + 1e-8)  # 归一化？
                mean_new, sigma_new, _ = net_new(mb_obs)
                pis_new = Normal(mean_new, sigma_new)
                new_log_prob, _ = evaluate_actions(pis_new, mb_actions)
                ratio_new = torch.exp(new_log_prob - old_log_prob)  # 新老策略对数的比率
                surr1 = ratio_new * mb_advs_ex
                surr2 = torch.clamp(ratio_new, 1 - self.args.clip, 1 + self.args.clip) * mb_advs_ex
                in_policy_loss = -torch.min(surr1, surr2).mean()  # 通过新老策略计算策略损失
                # 计算 in_value_loss
                _, mb_values_ex = self.intrinsic_net(mb_obs)
                in_value_loss = (mb_returns_ex - mb_values_ex).pow(2).mean()
                # 计算 intrinsic_net 的总损失 in_total_loss
                in_total_loss = in_policy_loss + self.args.vloss_coef * in_value_loss
                # 根据in_total_loss计算梯度
                eta_grads = torch.autograd.grad(in_total_loss, self.intrinsic_net.parameters())
                # 利用梯度更新 intrinsic_net 的参数
                for param, grad in zip(self.intrinsic_net.parameters(), eta_grads):
                    if param.grad is None:
                        param.grad = torch.zeros_like(param.data)
                        param.grad.data.copy_(grad.data)
                    else:
                        param.grad.data.copy_(grad.data)
                self.intrinsic_optimizer.step()

        return policy_loss.item(), value_loss.item(), ent_loss.item()   #policy损失很小，value损失几百，ent损失1.4左右

class mlp_net(nn.Module):
    def __init__(self, hidden_dim, act_dim, mid_dim):
        super(mlp_net, self).__init__()
        # actor
        self.fc1_a = nn.Linear(hidden_dim, mid_dim)
        self.fc2_a = nn.Linear(mid_dim, mid_dim)
        self.action_mean = nn.Linear(mid_dim, act_dim)
        self.action_mean.weight.data.mul_(0.1)
        self.action_mean.bias.data.zero_()
        self.sigma_log = nn.Parameter(torch.zeros(1, act_dim))
        # critic
        self.fc1_v = nn.Linear(hidden_dim, mid_dim)
        self.fc2_v = nn.Linear(mid_dim, mid_dim)
        self.value = nn.Linear(mid_dim, 1)
        self.value.weight.data.mul_(0.1)
        self.value.bias.data.zero_()
    def forward(self, x):
        # output pi
        x_a = torch.tanh(self.fc1_a(x))
        x_a = torch.tanh(self.fc2_a(x_a))
        mean = self.action_mean(x_a)
        sigma_log = self.sigma_log.expand_as(mean)
        sigma = torch.exp(sigma_log)
        # pi = Normal(mean, sigma)
        # output state_value
        x_v = torch.tanh(self.fc1_v(x))
        x_v = torch.tanh(self.fc2_v(x_v))
        state_value = self.value(x_v)
        # return pi, state_value
        return mean,sigma,state_value


class mlp_inv_net(nn.Module):
    def __init__(self, state_dim, mid_dim):
        super(mlp_inv_net, self).__init__()
        # 状态的特征学习层
        self.fc1_feat_in = nn.Linear(state_dim, mid_dim)
        self.fc2_feat_in = nn.Linear(mid_dim, mid_dim)
        self.feat_in = nn.Linear(mid_dim, mid_dim)
        # 学习状态值
        self.fc1_v_ex = nn.Linear(state_dim, mid_dim)
        self.fc2_v_ex = nn.Linear(mid_dim, mid_dim)
        self.v_ex = nn.Linear(mid_dim, 1)
        self.v_ex.weight.data.mul_(0.1)
        self.v_ex.bias.data.zero_()
    def forward(self, x):
        # 学习状态的特征
        x_feat_in = F.relu(self.fc1_feat_in(x))
        x_feat_in = F.relu(self.fc2_feat_in(x_feat_in))
        feat_in = self.feat_in(x_feat_in)
        # 学习状态的值函数
        x_v_ex = F.relu(self.fc1_v_ex(x))
        x_v_ex = F.relu(self.fc2_v_ex(x_v_ex))
        v_ex = self.v_ex(x_v_ex)
        return feat_in, v_ex


def get_output_folder(parent_dir, env_name):
    os.makedirs(parent_dir, exist_ok=True)
    parent_dir = os.path.join(parent_dir, env_name)
    parent_dir = parent_dir + '-' + datetime.datetime.now().strftime("%y_%m_%d_%H-%M-%f")
    os.makedirs(parent_dir, exist_ok=True)
    return parent_dir


def format_o(o):
    o = torch.cat((torch.tensor(o[0]), torch.tensor(o[1].astype(float)).reshape(-1)))
    return o


def prod(factors):
    return reduce(operator.mul, factors, 1)
def get_space_dim(space):
    if type(space) == Dict:
        return sum([get_space_dim(v) for k, v in space.spaces.items()])
    elif type(space) == Discrete:
        return space.n
    else:
        return prod(space.shape)


def prRed(prt):
    print("\033[91m {}\033[00m" .format(prt))
def prGreen(prt):
    print("\033[92m {}\033[00m" .format(prt))
def prYellow(prt):
    print("\033[93m {}\033[00m" .format(prt))
def prLightPurple(prt):
    print("\033[94m {}\033[00m" .format(prt))
def prPurple(prt):
    print("\033[95m {}\033[00m" .format(prt))
def prCyan(prt):
    print("\033[96m {}\033[00m" .format(prt))
def prLightGray(prt):
    print("\033[97m {}\033[00m" .format(prt))
def prBlack(prt):
    print("\033[98m {}\033[00m" .format(prt))


class BeliefModuleDeter(nn.Module):
    def __init__(self, state_space, action_space, encoder_dim, encoder_heads, encoder_ff_hid, encoder_layers=1, hidden_size=32, num_layers=3,
                 hidden_dim=8, dropout=0.0, rescaling=False,  causal=False, conv=False, lstm=False, only_last_belief=False, pred_to_pi=False):
        super(BeliefModuleDeter, self).__init__()
        # self.device=device
        # Encoder Properties
        self.state_dim = state_space.shape[0]
        self.input_mask = None
        self.only_last_belief = only_last_belief
        self.pred_to_pi = pred_to_pi
        self.rescaling = rescaling
        self.encoder = TransformerEncoder(state_space, action_space, encoder_dim, encoder_heads, encoder_ff_hid, encoder_layers, hidden_dim, dropout, rescaling, causal, conv)
        self.output_mapping = nn.Linear(hidden_dim, self.state_dim, bias=True)
    def forward(self, extended_states): #对状态编码
        encoded_state = self.encoder(extended_states)
        if not self.pred_to_pi: #是否将编码后的状态用于预测
            return encoded_state[:, -1, :].squeeze(1)
        pred = self.encode_to_predict(encoded_state)
        return pred[:, -1, :].squeeze(1)
    def encode_to_predict(self, encoded_state):
        pred = self.output_mapping(encoded_state)   #根据编码后的，利用output_mapping（线性神经网络）预测状态值，那应该需要计算预测网络的loss，更新参数。
        if self.rescaling:
            pred = pred * self.encoder.input_mapping.state_scaling
        return pred
    def predict(self, extended_states):
        encoded_state = self.encoder(extended_states)   #编码状态
        return self.encode_to_predict(encoded_state)    #编码-预测


class TransformerEncoder(nn.Module):
    def __init__(self, state_space, action_space, encoder_dim, encoder_heads, encoder_ff_hid, encoder_layers=1,
                 hidden_dim=8, dropout=0.0, rescaling=False, causal=False, conv=False, output_activation='nn.ReLU'):
        super(TransformerEncoder, self).__init__()
        # self.device=device
        # Encoder Properties
        self.encoder_dim = encoder_dim
        self.encoder_ff_hid = encoder_ff_hid
        self.encoder_layers = encoder_layers
        self.encoder_heads = encoder_heads
        self.dropout = dropout
        self.hidden_dim = hidden_dim
        # Encoder Options
        self.rescaling = rescaling
        self.causal = causal
        self.input_mask = None
        # Input Mapping
        self.input_mapping = InputMapping(state_space, action_space, encoder_dim, rescaling=rescaling, conv=conv)
        # Positional Encoding & Normalization Layer
        self.positional_encoding = PositionalEncoding(encoder_dim, dropout=0.0, max_len=50) #不懂位置编码，学学B站
        self.norm_layer = nn.LayerNorm(self.encoder_dim, eps=1e-5)
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(self.encoder_dim, nhead=encoder_heads,dim_feedforward=encoder_ff_hid,dropout=dropout, activation='relu') #编码器前馈层维度=8
        self.encoder = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=encoder_layers, norm=None)
        self.output_mapping = nn.Linear(encoder_dim, hidden_dim, bias=True)
        self.output_activation = eval(output_activation+'()')
    @staticmethod
    def _generate_square_subsequent_mask(sz):
        """Generate a mask to ensure causality."""
        mask = torch.tril(torch.ones(sz, sz))
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask
    def forward(self, extended_states):  # 对状态进行transformer编码
        '1.输入映射'
        x = self.input_mapping(extended_states)
        if self.causal:
            device = x.device
            if self.input_mask is None or self.input_mask.size(0) != x.size(1):
                self.input_mask = self._generate_square_subsequent_mask(x.size(1)).to(device)
        '2.位置编码'
        x = self.positional_encoding(x.transpose(0, 1))
        x = self.norm_layer(x)
        # Encoder Self-Attention
        '3.正式编码'
        # Transformer编码层（Transformer Encoder Layer）是Transformer模型的核心组件之一，其主要作用是对输入序列进行编码，捕捉序列中元素之间的依赖关系，并生成更高层次的特征表示。
        # 每个Transformer编码层通常由以下两个主要部分组成：自注意力机制（Self-Attention Mechanism）和前馈神经网络（Feed-Forward Neural Network）。
        encoded_state = self.encoder(x, mask=self.input_mask)
        '4.输出映射'
        encoded_state = self.output_mapping(encoded_state.transpose(0, 1))
        encoded_state = self.output_activation(encoded_state)
        return encoded_state


class InputMapping(nn.Module):
    def __init__(self, state_space, action_space, encoder_dim, rescaling=False, conv=False):
        super(InputMapping, self).__init__()
        # self.device=device
        # Access env dimensions
        self.state_dim = state_space.shape[0]
        self.action_dim = action_space.shape[0]
        self.rescaling = rescaling
        # Setup rescaling factor if rescale option is active
        if self.rescaling:
            self.low_state_value = state_space.low
            self.high_state_value = state_space.high
            self.low_action_value = action_space.low
            self.high_action_value = action_space.high
            self.action_scaling = torch.from_numpy(np.max((self.high_action_value, -self.low_action_value), 0)).reshape(1, 1, -1)
            self.state_scaling = torch.from_numpy(np.max((self.high_state_value, -self.low_state_value), 0)).reshape(1, 1, -1)
        # The option to use convolutions is not implemented
        if conv:
            raise NotImplementedError
        else:
            self.linear = nn.Linear(self.state_dim + self.action_dim, encoder_dim, bias=True)
            # self.linear = nn.Linear(self.state_dim + self.action_dim, encoder_dim*2, bias=True)
            self.input_mapping = self.mapping_lin
        # self.glu = nn.GLU(dim=-1)  # 在最后一个维度上应用GLU门控
        self.relu = nn.ReLU()
    def mapping_conv(self, extended_states):
        raise NotImplementedError
    def mapping_lin(self, extended_states):
        # Form pairs of (last_observed_state, action) for all the actions in the extended state     #从extended state中提取出所有的状态-动作对
        state = extended_states[:, :self.state_dim].reshape(extended_states.size(0), 1, self.state_dim)
        action = extended_states[:, self.state_dim:].reshape(extended_states.size(0), -1, self.action_dim)
        if self.rescaling:
            state = state / self.state_scaling
            action = action / self.action_scaling
        x = state.repeat(1, action.size(1), 1)  #对状态进行动作第二维的操作，是为了匹配出状态-动作对
        x = torch.cat((x, action), dim=2)  #在第三维度将和action同样维度的state和action，构成每个状态-动作对
        x = x.float()
        x = self.linear(x)
        # x = self.glu(x)  # 应用GLU门控
        x = self.relu(x)
        return x
    def forward(self, x):
        return self.input_mapping(x)


class PositionalEncoding(nn.Module):
    #位置编码（Positional Encoding）的作用是为模型提供输入序列中每个元素的位置信息，以便模型能够利用这些信息来捕捉序列中的顺序依赖关系。
    #位置编码的维度：位置编码的维度通常与输入嵌入的维度相同，这样可以确保位置信息能够与输入数据无缝结合。例如，如果输入嵌入的维度是 d，那么位置编码的维度也是 d。
    #位置编码的添加方式：位置编码通常通过简单地将位置嵌入向量与输入嵌入向量相加来实现。这种方法简单且有效，能够将位置信息注入到输入数据中，而不改变输入数据的维度。
    """ Adapted from:https://pytorch.org/tutorials/beginner/transformer_tutorial.html"""
    def __init__(self, d_model, dropout=0.1, max_len=5000, append=False):   #d_model：输入映射输出的维度：encoder_dim。
        super(PositionalEncoding, self).__init__()
        # self.device=device
        self.dropout = nn.Dropout(p=dropout)
        self.append = append
        pe = torch.zeros(max_len, d_model)  #(5000,64)为0
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) #生成（0,5000）的位置
        div_term = torch.exp(torch.arange(1, d_model+1, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)    #位置信息的注入方式：一种方法是使用固定的位置编码，如正弦和余弦函数。这种方法通过不同频率的正弦和余弦函数为每个位置生成唯一的编码。这种编码方式不仅能够提供绝对位置信息，还能提供相对位置信息，并且在处理长序列时具有较好的性能。
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)
        self.register_buffer('pe', pe)
    def forward(self, x):
        if self.append:
            x = torch.cat((x,self.pe[:x.size(0), :].repeat(1,x.size(1),1)),2)
        else:
            x = x + self.pe[:x.size(0), :]  #位置编码的添加方式：位置编码通常通过简单地将位置嵌入向量与输入嵌入向量相加来实现。
        return self.dropout(x)


class PredBuffer:
    def __init__(self, state_dim, obs_dim, size, batch_size, delay):
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.delay = delay
        self.batch_size = batch_size
        self.obs_buf = np.zeros(combined_shape(size, obs_dim), dtype=np.float32)
        self.state_buf = np.zeros(combined_shape(size, state_dim), dtype=np.float32)
        # self.mask_buf = np.zeros(combined_shape(size, delay), dtype=np.bool)
        self.mask_buf = np.zeros(combined_shape(size, delay), dtype=np.bool_)
        self.ptr, self.size, self.max_size = 0, 0, size
    def store(self, obs, state):
        self.obs_buf[self.ptr] = obs    #存放的增广状态
        self.mask_buf[np.arange(self.ptr-self.delay+1,self.ptr+1)] = greater_equal.outer(np.arange(self.delay-1,-1,-1),np.arange(self.delay))   #这个较复杂
        self.state_buf[self.ptr] = state[0].reshape(-1) #存放的实际状态
        self.ptr = (self.ptr+1) % self.max_size #更新索引
        self.size = min(self.size+1, self.max_size) #不知道size怎么用
    def get_pred_data(self):    #得到PredBuffer中存放的轨迹数据
        """Call this at the end of an epoch to get all of the data from the buffer, to feed the prediction network."""
        idx = np.random.choice(np.arange(self.size), size=self.batch_size, replace=False)     #batch_size有点大，调小点。
        # Create hidden states  #下面三行是为了得到大小为batch_size的隐藏的真实状态就行。
        mask = self.mask_buf[idx]
        hidden_states = np.stack([np.roll(self.state_buf, -i, axis=0) for i in range(self.delay)], 1)
        hidden_states = hidden_states[idx]
        # return self.obs_buf[idx], hidden_states[mask], mask     # obs_buf就是存放的扩展状态值， hidden_states就是存放的真实状态值。
        return self.obs_buf[idx], hidden_states, mask  # obs_buf就是存放的扩展状态值， hidden_states就是存放的真实状态值。



def select_actions(pi):
    # mean, std = pi
    # actions = Normal(mean, std).sample()
    actions = pi.sample()
    return actions

def log_prob_from_distribution(pi, action):
    return pi.log_prob(action).sum(axis=-1)


def get_space_dim(space):
    if type(space) == Dict:
        return sum([get_space_dim(v) for k, v in space.spaces.items()])
    elif type(space) == Discrete:
        return space.n
    else:
        return prod(space.shape)


def combined_shape(length, shape=None):
    if shape is None:
        return (length,)
    return (length, shape) if np.isscalar(shape) else (length, *shape)


def compute_rewards(intrinsic_net, obs, obs_, requires_grad=False):
    obs_tensor = torch.tensor(obs, dtype=torch.float32)
    obs_next_tensor = torch.tensor(obs_, dtype=torch.float32)
    if not requires_grad:
        with torch.no_grad():
            feats_in, _ = intrinsic_net(obs_tensor)
            feats_in_next, _ = intrinsic_net(obs_next_tensor)
    else:
        feats_in, _ = intrinsic_net(obs_tensor)
        feats_in_next, _ = intrinsic_net(obs_next_tensor)

    feats_in = torch.nn.functional.normalize(feats_in, p=2, dim=1)
    feats_in_next = torch.nn.functional.normalize(feats_in_next, p=2, dim=1)
    feats_in = feats_in.unsqueeze(1)
    feats_in_next = feats_in_next.unsqueeze(1)
    feat_vec = torch.cat([feats_in, feats_in_next], dim=1)
    feat_vec_T = torch.transpose(feat_vec, 1, 2)
    kernel_mat = torch.matmul(feat_vec, feat_vec_T)
    rewards_in = torch.det(kernel_mat)
    return rewards_in.unsqueeze(-1) if requires_grad else rewards_in.unsqueeze(-1).detach().cpu().numpy()


def evaluate_actions(pi, actions):
    # mean, std = pi
    # normal_dist = Normal(mean, std)
    normal_dist = pi
    log_prob = normal_dist.log_prob(actions).sum(dim=1, keepdim=True)
    entropy = normal_dist.entropy().mean()
    return log_prob, entropy

def print_update(seed, epoch, episode_rewards, episode_costs, encoder_losses, policy_losses, value_losses, entropy_losses, elapsed_time, timings):
    # update_message = '[seed]: {0}\t[epoch]: {1}\t[reward]: {2:.4f}\t[cost]: {3:.4f}\t[encoder_loss]: {4:.4f}\t[policy_loss]: {5:.10f}\t[value_losses]: {6:.4f}\t[entropy_losses]: {7:.4f}\t[timings]: {8:.4f}'
    # elapsed_time_str = ''.join(str(elapsed_time).split('.')[0])
    # format_args = (seed, epoch, episode_rewards[-1], episode_costs[-1], encoder_losses[-1], policy_losses[-1], value_losses[-1], entropy_losses[-1], timings[-1])
    # prYellow(update_message.format(*format_args))


    # update_message = '[seed]: {0}\t[epoch]: {1}\t[reward]: {2:.4f}\t[cost]: {3:.4f}\t[encoder_loss]: {4:.4f}\t[policy_loss]: {5:.4f}\t[value_loss]: {6:.4f}\t[entropy_loss]: {7:.4f}\t[time]: {8:.4f}'
    # format_args = (seed, epoch, episode_rewards[-1], episode_costs[-1], encoder_losses[-1], policy_losses[-1], value_losses[-1], entropy_losses[-1], timings[-1])

    update_message = '[seed]: {0}\t[epoch]: {1}\t[reward]: {2:.4f}\t[cost]: {3:.4f}\t[encoder_loss]: {4:.4f}\t[policy_loss]: {5:.4f}\t[value_loss]: {6:.4f}\t[entropy_loss]: {7:.4f}'
    format_args = (seed, epoch, episode_rewards[-1], episode_costs[-1], encoder_losses[-1], policy_losses[-1], value_losses[-1],entropy_losses[-1])

    prYellow(update_message.format(*format_args))

    # print(f"[seed]: {seed}\t[epoch]: {epoch}\t[reward]: {episode_rewards[-1]:.4f}\t[cost]: {episode_costs[-1]:.4f}\t[encoder_loss]: {encoder_losses[-1]:.4f}\t[policy_loss]: {policy_losses[-1]:.4f}\t[value_loss]: {value_losses[-1]:.4f}\t[entropy_loss]: {entropy_losses[-1]:.4f}\t[time]: {timings[-1]:.4f}")