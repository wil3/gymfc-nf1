""" 
Data structure for implementing experience replay

Author: Patrick Emami
"""
from collections import deque
import random
import numpy as np

class ReplayBuffer(object):

    def __init__(self, buffer_size, random_seed=123, priority='uniform', alpha=0):
        """
        The right side of the deque contains the most recent experiences 
        """
        self.buffer_size = buffer_size
        self.count = 0
        self.buffer = deque()
        self.idx = deque()
        random.seed(random_seed)
        self.priority = priority
        self.alpha = alpha
        if priority is not 'uniform':
            if priority in ('stochastic', 'rank'):
                self.p_max = 1.0;
                self.TD_buffer = deque();

    def add(self, s, a, r, t, s2):
        experience = (s, a, r, t, s2)
        if self.count < self.buffer_size: 
            self.buffer.append(experience)
            self.idx.append(self.count)
            if self.priority is not 'uniform':
                if self.priority in ('stochastic', 'rank'):
                    self.TD_buffer.append(self.p_max)
            self.count += 1
        else:
            self.buffer.popleft()
            self.buffer.append(experience)
            if self.priority is not 'uniform':
                if self.priority in ('stochastic', 'rank'):
                    self.TD_buffer.popleft()
                    self.TD_buffer.append(self.p_max)

    def size(self):
        return self.count

    def sample_batch(self, batch_size):
        #batch = []

        if self.count < batch_size:
            batch_size = count
            #batch = random.sample(self.buffer, self.count)
        #else:
        #    batch = random.sample(self.buffer, batch_size)
        
        if self.priority is not 'uniform':
            if self.priority is 'stochastic':
                Pr = np.array(self.TD_buffer) ** self.alpha
                Pr = Pr/Pr.sum()
                batch_idx = np.random.choice(self.idx, size=batch_size, replace=False, p=Pr)
            if self.priority is 'rank':
                Pr = 1
        else:
            batch_idx = np.random.choice(self.idx, size=batch_size, replace=False)

        s_batch = np.array([self.buffer[id][0] for id in batch_idx])
        a_batch = np.array([self.buffer[id][1] for id in batch_idx])
        r_batch = np.array([self.buffer[id][2] for id in batch_idx])
        t_batch = np.array([self.buffer[id][3] for id in batch_idx])
        s2_batch = np.array([self.buffer[id][4] for id in batch_idx])

        return s_batch, a_batch, r_batch, t_batch, s2_batch, batch_idx

    def update_priorities(self, batch_idx, TD_errors):
        if batch_idx.shape[0] is not TD_errors.shape[0]:
            raise ValueError('Length of TD errors should match length of batch indices')
        else:
            # Assumes that if the TD error and batch inedex are equal dimensions, the input is correct
            for list_idx, global_idx in enumerate(batch_idx):
                self.TD_buffer[global_idx] = abs(TD_errors[list_idx].copy())
        

    def clear(self):
        self.buffer.clear()
        self.count = 0


