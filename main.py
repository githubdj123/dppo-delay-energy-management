from argument import get_args
from DPPO import *
import json
import numpy as np
from random_generator_battery import ESSEnv
from utils.delays import DelayWrapper
import os



# from utils.various import *



if __name__ == '__main__':
    args = get_args()
    return_record = {'episode_reward': [], 'episode_cost': []}

    save_dir = get_output_folder(args.save_dir, args.env_name)
    with open(os.path.join(save_dir, 'model_parameters.txt'), 'w') as text_file:
        json.dump(args.__dict__, text_file, indent=2)   #这段代码把训练时用的所有超参数（存在 args 里）一次性导出成 人类可读的 JSON 文件 model_parameters.txt，方便以后复现实验或查错。
    prGreen('current save dir: {}'.format(save_dir))

    for seed in args.seeds_list:
        env = ESSEnv()
        env = DelayWrapper(env, delay=args.delay, without_SEM=False)    #有SEM
        # env = DelayWrapper(env, delay=args.delay, without_SEM=True)   #无SEM
        prYellow('current delay steps: {}'.format(args.delay))

        trainer = DPPO_agent(args, env, seed)
        episode_reward, episode_cost = trainer.train(args, seed)
        return_record['episode_reward'].extend(episode_reward)
        return_record['episode_cost'].extend(episode_cost)

    np.save(save_dir+'/episode_reward.npy', np.array(return_record['episode_reward']))
    np.save(save_dir+'/episode_cost.npy', np.array(return_record['episode_cost']))
    print('训练结果已保存')
    a=1