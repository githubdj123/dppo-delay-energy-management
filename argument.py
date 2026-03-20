import argparse


def get_args():
    parse = argparse.ArgumentParser()
    '''delayed belief args'''
    # General Arguments for Training and Testing TRPO
    # parse.add_argument('--seeds_list', nargs='+', type=int, default=[1234,2234,3234,4234,5234], help='Seed for Reproducibility purposes.')   #重现性种子  [1234,3234,5234]          #1234，5234都效果不好，
    # parse.add_argument('--seeds_list', nargs='+', type=int, default=[1234,3234,5234], help='Seed for Reproducibility purposes.')   #重现性种子  [1234,3234,5234]
    parse.add_argument('--seeds_list', nargs='+', type=int, default=[3234], help='Seed for Reproducibility purposes.')
    parse.add_argument('--delay', type=int, default=3, help='Number of Delay Steps for the Environment.')
    parse.add_argument('--mode', default='train', type=str, choices=['train', 'test'])
    parse.add_argument('--stochastic_delays', action='store_true', help='Use stochastic delays.')
    parse.add_argument('--delay_proba', type=float, default=0.7, help='Probability of Observation for the Delay Process.')
    parse.add_argument('--max_delay', default=50, type=int, help='Maximum delay of the environment.')
    parse.add_argument('--env_name', default='EMSEnv', type=str)

    # Train Specific Arguments
    parse.add_argument('--epochs', type=int, default=100, help='Number of Epochs of Training.') #训练的episodes数
    parse.add_argument('--steps_per_epoch', type=int, default=24, help='Number of Steps per Epoch.')  #源5000   每个episode的steps数
    parse.add_argument('--gamma', type=float, default=0.99, help='Discount Factor.')
    parse.add_argument('--delta', type=float, default=0.1, help='TRPO Max KL Divergence.')
    parse.add_argument('--max_ep_len', type=int, default=250, help='Max Number of Steps per Episode')   #每个epoch下最大的step数，用于判断是否超时。  max_ep_len有必要要么？？？
    parse.add_argument('--save_period', type=int, default=1, help='Save models learned parameters every save_period.')

    'policy,value,GAE参数全部换成ddpg/ppo'
    # Policy Network Specific Arguments
    parse.add_argument('--pi_hid', type=int, default=64, help='Number of Neurons in each Hidden Layers.')
    parse.add_argument('--pi_l', type=int, default=2, help='Number of Hidden Layers in each Network.')
    parse.add_argument('--pi_activation', default='nn.ReLU', type=str)
    parse.add_argument('--damping_coeff', type=float, default=0.1, help='Numerical stability for Hessian Product')  #黑森积的数值稳定性，不懂？
    parse.add_argument('--cg_iters', type=int, default=10, help='CG Iterations for Hessian Product')    #黑森积的 CG 迭代，不懂？
    parse.add_argument('--backtrack_iters', type=int, default=10, help='Max Backtracking Iterations for Line Search')   #直线搜索的最大回溯迭代次数，不懂？
    parse.add_argument('--backtrack_coeff', type=float, default=0.8, help='Distance for each Backtracking Iteration')   #每次溯源迭代的距离，不懂？
    # Value Function Specific Arguments
    parse.add_argument('--v_hid', type=int, default=64, help='Number of Neurons in each Hidden Layers.')
    parse.add_argument('--v_l', type=int, default=1, help='Number of Hidden Layers in each Network.')
    parse.add_argument('--vf_lr', type=float, default=0.01, help='Value Function Adam Learning Rate.')  #状态值函数adam学习率
    parse.add_argument('--v_iters', type=int, default=3, help='Value Function number of Iterations per Epoch.') #每个episode下值函数的迭代次数
    # Generalized Advantage Estimation Specific Arguments
    parse.add_argument('--lam', type=float, default=0.97, help='Lambda Coefficient for GAE.')   #广义优势估计的系数

    # Transformer Encoder Specific Arguments
    parse.add_argument('--pretrain_epochs', type=int, default=30, help='Epochs for Encoder Pre-Training.')  #原应该指的是探索过程，这部分不用于更新ac
    parse.add_argument('--pretrain_steps', type=int, default=24, help='Epochs for Encoder Pre-Training.') #原5000。   相当于target_step 4096
    parse.add_argument('--epochs_belief_training', type=int, default=50, help='Epochs for Encoder Pre-Training.')  #原200。  前 epochs_belief_training 用于更新encoder  如果 epochs_belief_training = epochs , 训练过程全程训练encoder。
    parse.add_argument('--enc_dim', type=int, default=64, help='Encoder Dimension.')
    parse.add_argument('--enc_heads', type=int, default=2, help='Encoder heads for Multi-Attention.')   #多注意编码器头
    parse.add_argument('--enc_ff', type=int, default=8, help='Encoder FeedForward layer dimension.')
    parse.add_argument('--enc_l', type=int, default=1, help='Encoder number of layers.')
    parse.add_argument('--enc_rescaling', action='store_true', help='Whether activate State Rescaling or not.') #状态缩放
    parse.add_argument('--enc_causal', action='store_true', help='Whether using a Causal Enc. or Standard Enc.')    #无论是使用因果编码器还是标准编码器
    parse.add_argument('--enc_pred_to_pi', action='store_true', help='Whether feeding Pi with Prediction or Encoded State.')    #是否用预测或编码状态喂养 Pi
    parse.add_argument('--only_last_belief', action='store_true', help='Learn only the last belief distribution.')
    parse.add_argument('--train_enc_iters', type=int, default=1, help='Encoder Adam Optimizer iterations per epoch.')
    parse.add_argument('--enc_lr', type=float, default=5e-3, help='Encoder Adam Optimizer Learning Rate.')
    parse.add_argument('--size_pred_buf', type=int, default=100000, help='Size of the prediction buffer.')
    parse.add_argument('--batch_size_pred', type=int, default=21, help='Batch size for the prediction training.')     #5000有点大，调小点。      #就是batch_size
    parse.add_argument('--use_belief', action='store_true', help='Force the network to use belief module.')
    # Masked Autoregressive Flow Specific Arguments
    parse.add_argument('--hidden_dim', default=7, type=int, help='Number of Encoder Layers')
    parse.add_argument('--n_blocks_maf', default=5, type=int, help='Number of MAF Layers')
    parse.add_argument('--hidden_dim_maf', default=16, type=int, help='Number of Encoder Layers')
    # LSTM Encoder Specific Arguments (Only Deterministic Delays)
    parse.add_argument('--lstm', action='store_true', help='Use LSTM encoder.')
    parse.add_argument('--n_layers', type=int, default=3, help='.')
    parse.add_argument('--hidden_size', type=int, default=16, help='.')
    # Convolution pre-processing
    parse.add_argument('--convolutions', action='store_true', help='Whether to pre-process input with a convolution.')
    # Folder Management Arguments
    parse.add_argument('--save_dir', default='result', type=str, help='Output folder for the Trained Model')

    'undelay DDPG'
    parse.add_argument('--net_dim', type=int, default=64, help='.')
    parse.add_argument('--learning_rate', type=float, default=2**-14, help='learning_rate.')
    parse.add_argument('--if_per_or_gae', type=bool, default=False, help='if_per_or_gae.')
    parse.add_argument('--max_memo', type=int, default=1000000, help='capacity of replay buffer.')

    parse.add_argument('--batch_size', type=int, default=4096, help='Batch size for PPO training.')
    parse.add_argument('--repeat_times', type=float, default=2**3, help='repeat_times.')
    parse.add_argument('--soft_update_tau', type=float, default=2**-8, help='Encoder Adam Optimizer Learning Rate.')
    parse.add_argument('--target_step', type=int, default=4096, help='target_step.')



    '''reward shaping args'''
    parse.add_argument('--mid_dim', type=int, default=64, help='mid_dim.')
    parse.add_argument('--cuda', action='store_true', help='use cuda do the training')
    parse.add_argument('--ac_lr', type=float, default=3e-5, help='learning rate of the ac_net')
    parse.add_argument('--intrinsic_lr', type=float, default=3e-5, help='learning rate of the intrinsic_net')
    parse.add_argument('--eps', type=float, default=1e-5, help='param for adam optimizer')
    parse.add_argument('--r_ext_coef', type=int, default=1)
    parse.add_argument('--r_in_coef', type=int, default=1)
    parse.add_argument('--vloss_coef', type=float, default=1, help='the coefficient of value loss')
    parse.add_argument('--ent_coef', type=float, default=0.0, help='the entropy loss coefficient')
    parse.add_argument('--lr', type=float, default=3e-4, help='learning rate of the algorithm')




    # parse.add_argument('--gamma', type=float, default=0.99, help='the discount factor of RL')
    # parse.add_argument('--seed', type=int, default=123, help='the random seeds')
    # parse.add_argument('--env-name', type=str, default='Hopper-v2', help='the environment name')
    # parse.add_argument('--batch-size', type=int, default=32, help='the batch size of updating')

    # parse.add_argument('--epoch', type=int, default=10, help='the epoch during training')
    # parse.add_argument('--vloss-coef', type=float, default=1, help='the coefficient of value loss')
    # parse.add_argument('--ent-coef', type=float, default=0.0, help='the entropy loss coefficient')
    parse.add_argument('--tau', type=float, default=0.95, help='gae coefficient')
    # parse.add_argument('--cuda', action='store_true', help='use cuda do the training')
    # parse.add_argument('--transition_model_type', type=str, default='probabilistic', help='the transition model')
    # parse.add_argument('--encoder_feature_dim', type=int, default=64, help='encoder feature dimension')
    #
    # parse.add_argument('--total-frames', type=int, default=int(1e6), help='the total frames for training')  #total_steps
    # parse.add_argument('--nsteps', type=int, default=2048, help='the steps to collect samples') #每个episode的steps
    # parse.add_argument('--num-workers', type=int, default=1, help='the number of workers to collect samples')   #同时收集样本的工人数
    #
    # parse.add_argument('--dist', type=str, default='gauss', help='the distributions for sampling actions')
    parse.add_argument('--clip', type=float, default=0.2, help='the ratio clip param')
    # parse.add_argument('--save-dir', type=str, default='saved_models/', help='the folder to save models')
    # parse.add_argument('--lr-decay', action='store_true', help='if using the learning rate decay during decay')
    # parse.add_argument('--lr-in', type=float, default=1e-4, help='the lr for intrinsic module')
    # parse.add_argument('--max-grad-norm', type=float, default=0.5, help='grad norm')
    # parse.add_argument('--display-interval', type=int, default=10, help='the interval that display log information')
    # parse.add_argument('--env-type', type=str, default='mujoco', help='the type of the environment')
    # parse.add_argument('--metric-type', type=str, default='no_inv', help='metric type w/o inv')
    # parse.add_argument('--log-dir', type=str, default='logs', help='the folders to save the log files')
    # parse.add_argument('--r-ext-coef', type=float, default=1, help='dont use the extrinsic reward if 0')
    # parse.add_argument('--r-in-coef', type=float, default=1, help='dont use the intrinsic reward if 0')
    # parse.add_argument('--reward-delay-freq', type=int, default=1, help='the reward delay')
    # parse.add_argument('--log-data-dir', type=str, default='log_data', help='the log data for save .pt file')
    args = parse.parse_args()
    return args