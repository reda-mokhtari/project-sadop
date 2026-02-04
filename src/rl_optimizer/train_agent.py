"""
RL Agent Trainer
Trains the reinforcement learning agent for index optimization
"""

import numpy as np
from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import matplotlib.pyplot as plt
from pathlib import Path
import logging
from typing import List
import json

from src.rl_optimizer.environment import IndexOptimizationEnv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RewardLogger(BaseCallback):
    """
    Custom callback for logging rewards and other metrics during training
    """
    
    def __init__(self, verbose=0):
        super(RewardLogger, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_count = 0
    
    def _on_step(self) -> bool:
        # Get info from the last step
        if len(self.locals['infos']) > 0:
            info = self.locals['infos'][0]
            
            # Check if episode finished
            if self.locals.get('dones', [False])[0]:
                self.episode_count += 1
                episode_reward = sum(self.locals.get('rewards', [0]))
                
                self.episode_rewards.append(episode_reward)
                
                if self.episode_count % 10 == 0:
                    avg_reward = np.mean(self.episode_rewards[-10:])
                    logger.info(f"Episode {self.episode_count}: Avg Reward (last 10) = {avg_reward:.4f}")
        
        return True
    
    def _on_training_end(self) -> None:
        logger.info(f"Training completed. Total episodes: {self.episode_count}")


class RLTrainer:
    """Trains RL agents for index optimization"""
    
    def __init__(self, 
                 env: IndexOptimizationEnv,
                 algorithm: str = 'DQN',
                 model_save_path: Path = None):
        """
        Initialize trainer
        
        Args:
            env: Index optimization environment
            algorithm: RL algorithm ('DQN', 'PPO', 'A2C')
            model_save_path: Path to save trained model
        """
        self.env = env
        self.algorithm = algorithm
        self.model_save_path = model_save_path or Path('./models/rl_agent')
        self.model = None
        
        logger.info(f"Initialized RLTrainer with {algorithm} algorithm")
    
    def create_model(self, learning_rate: float = 0.0003, **kwargs):
        """
        Create the RL model
        
        Args:
            learning_rate: Learning rate
            **kwargs: Additional algorithm-specific parameters
        """
        # Create vectorized environment
        vec_env = DummyVecEnv([lambda: Monitor(self.env)])
        
        if self.algorithm == 'DQN':
            self.model = DQN(
                'MlpPolicy',
                vec_env,
                learning_rate=learning_rate,
                buffer_size=kwargs.get('buffer_size', 10000),
                learning_starts=kwargs.get('learning_starts', 100),
                batch_size=kwargs.get('batch_size', 64),
                tau=kwargs.get('tau', 1.0),
                gamma=kwargs.get('gamma', 0.99),
                exploration_fraction=kwargs.get('exploration_fraction', 0.1),
                exploration_final_eps=kwargs.get('exploration_final_eps', 0.01),
                target_update_interval=kwargs.get('target_update_interval', 10),
                verbose=1,
                tensorboard_log=f"./logs/tensorboard/{self.algorithm}"
            )
        
        elif self.algorithm == 'PPO':
            self.model = PPO(
                'MlpPolicy',
                vec_env,
                learning_rate=learning_rate,
                n_steps=kwargs.get('n_steps', 2048),
                batch_size=kwargs.get('batch_size', 64),
                n_epochs=kwargs.get('n_epochs', 10),
                gamma=kwargs.get('gamma', 0.99),
                gae_lambda=kwargs.get('gae_lambda', 0.95),
                clip_range=kwargs.get('clip_range', 0.2),
                verbose=1,
                tensorboard_log=f"./logs/tensorboard/{self.algorithm}"
            )
        
        elif self.algorithm == 'A2C':
            self.model = A2C(
                'MlpPolicy',
                vec_env,
                learning_rate=learning_rate,
                n_steps=kwargs.get('n_steps', 5),
                gamma=kwargs.get('gamma', 0.99),
                gae_lambda=kwargs.get('gae_lambda', 1.0),
                ent_coef=kwargs.get('ent_coef', 0.0),
                vf_coef=kwargs.get('vf_coef', 0.5),
                max_grad_norm=kwargs.get('max_grad_norm', 0.5),
                verbose=1,
                tensorboard_log=f"./logs/tensorboard/{self.algorithm}"
            )
        
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
        
        logger.info(f"Created {self.algorithm} model")
    
    def train(self, total_timesteps: int = 100000, eval_freq: int = 1000):
        """
        Train the model
        
        Args:
            total_timesteps: Total training timesteps
            eval_freq: Evaluation frequency
        """
        if self.model is None:
            raise ValueError("Model must be created before training")
        
        logger.info(f"Starting training for {total_timesteps} timesteps...")
        
        # Create callbacks
        reward_logger = RewardLogger()
        
        # Evaluation callback
        eval_env = DummyVecEnv([lambda: Monitor(self.env)])
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=f"./models/best_{self.algorithm}",
            log_path=f"./logs/eval_{self.algorithm}",
            eval_freq=eval_freq,
            deterministic=True,
            render=False
        )
        
        # Train
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=[reward_logger, eval_callback],
            tb_log_name=f"{self.algorithm}_run"
        )
        
        logger.info("Training completed")
        
        # Save final model
        self.save_model()
        
        return reward_logger
    
    def evaluate(self, num_episodes: int = 10) -> dict:
        """
        Evaluate the trained model
        
        Args:
            num_episodes: Number of episodes to evaluate
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model must be loaded before evaluation")
        
        logger.info(f"Evaluating model for {num_episodes} episodes...")
        
        episode_rewards = []
        episode_lengths = []
        episode_performance_improvements = []
        
        for episode in range(num_episodes):
            obs, info = self.env.reset()
            initial_performance = info['initial_performance']
            
            done = False
            truncated = False
            episode_reward = 0
            step_count = 0
            
            while not (done or truncated):
                action, _states = self.model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = self.env.step(int(action))
                
                episode_reward += reward
                step_count += 1
            
            final_performance = info['new_performance']
            performance_improvement = initial_performance - final_performance
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(step_count)
            episode_performance_improvements.append(performance_improvement)
            
            logger.info(f"Episode {episode + 1}: Reward={episode_reward:.4f}, "
                       f"Improvement={performance_improvement:.4f}s, "
                       f"Steps={step_count}")
        
        metrics = {
            'avg_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'avg_length': np.mean(episode_lengths),
            'avg_performance_improvement': np.mean(episode_performance_improvements),
            'episode_rewards': episode_rewards,
            'episode_lengths': episode_lengths,
            'episode_improvements': episode_performance_improvements
        }
        
        logger.info(f"Evaluation Results:")
        logger.info(f"  Average Reward: {metrics['avg_reward']:.4f} (+/- {metrics['std_reward']:.4f})")
        logger.info(f"  Average Episode Length: {metrics['avg_length']:.2f}")
        logger.info(f"  Average Performance Improvement: {metrics['avg_performance_improvement']:.4f}s")
        
        return metrics
    
    def plot_training_progress(self, reward_logger: RewardLogger, save_path: Path = None):
        """Plot training progress"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot rewards
        axes[0].plot(reward_logger.episode_rewards)
        axes[0].set_title(f'{self.algorithm} - Episode Rewards')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Total Reward')
        axes[0].grid(True)
        
        # Plot moving average
        window = 10
        if len(reward_logger.episode_rewards) >= window:
            moving_avg = np.convolve(reward_logger.episode_rewards, 
                                    np.ones(window)/window, mode='valid')
            axes[1].plot(moving_avg)
            axes[1].set_title(f'{self.algorithm} - Moving Average Reward (window={window})')
            axes[1].set_xlabel('Episode')
            axes[1].set_ylabel('Average Reward')
            axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Saved training plot to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def save_model(self, path: Path = None):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("No model to save")
        
        save_path = path or self.model_save_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.model.save(save_path)
        logger.info(f"Saved model to {save_path}")
    
    def load_model(self, path: Path = None):
        """Load a trained model"""
        load_path = path or self.model_save_path
        
        if self.algorithm == 'DQN':
            self.model = DQN.load(load_path)
        elif self.algorithm == 'PPO':
            self.model = PPO.load(load_path)
        elif self.algorithm == 'A2C':
            self.model = A2C.load(load_path)
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
        
        logger.info(f"Loaded model from {load_path}")


def main():
    """Main training script"""
    from configs.config import config
    
    # Sample workload queries
    workload_queries = [
        "SELECT * FROM customers WHERE city = 'Paris'",
        "SELECT * FROM orders WHERE status = 'pending'",
        "SELECT c.*, COUNT(o.order_id) FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.customer_id",
        "SELECT p.*, AVG(oi.unit_price) FROM products p JOIN order_items oi ON p.product_id = oi.product_id GROUP BY p.product_id",
        "SELECT * FROM customers WHERE last_login < NOW() - INTERVAL 30 DAY",
    ]
    
    # Create environment (use sandbox database)
    env = IndexOptimizationEnv(
        host=config.MYSQL_SANDBOX_HOST,
        port=config.MYSQL_SANDBOX_PORT,
        database=config.MYSQL_SANDBOX_DATABASE,
        user=config.MYSQL_SANDBOX_USER,
        password=config.MYSQL_SANDBOX_PASSWORD,
        workload_queries=workload_queries
    )
    
    # Create trainer
    trainer = RLTrainer(env, algorithm=config.RL_ALGORITHM)
    
    # Create model
    trainer.create_model(
        learning_rate=config.RL_LEARNING_RATE,
        gamma=config.RL_GAMMA,
        buffer_size=config.RL_REPLAY_BUFFER_SIZE,
        batch_size=config.RL_BATCH_SIZE,
        target_update_interval=config.RL_TARGET_UPDATE_FREQ
    )
    
    # Train
    reward_logger = trainer.train(
        total_timesteps=config.RL_TRAINING_EPISODES * 100,  # Approx timesteps
        eval_freq=1000
    )
    
    # Plot results
    trainer.plot_training_progress(
        reward_logger,
        save_path=config.MODEL_DIR / f"training_progress_{config.RL_ALGORITHM}.png"
    )
    
    # Evaluate
    metrics = trainer.evaluate(num_episodes=10)
    
    # Save metrics
    with open(config.MODEL_DIR / f"eval_metrics_{config.RL_ALGORITHM}.json", 'w') as f:
        json.dump({k: v for k, v in metrics.items() if k not in ['episode_rewards', 'episode_lengths', 'episode_improvements']}, f, indent=2)
    
    # Cleanup
    env.close()
    
    logger.info("Training script completed successfully")


if __name__ == "__main__":
    main()
