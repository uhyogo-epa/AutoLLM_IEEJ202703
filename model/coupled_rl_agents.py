#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 15 12:48:29 2026

@author: morimoto
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cpu")

class Actor(nn.Module):
    """
    【隔離情報対応 Actor】
    環境から隔離抽出された『部分観測(3次元)』と、『協調設計パラメータ mu(2次元)』のみを統合して意思決定をおこなう。
    """
    def __init__(self, state_dim, action_dim, codesign_params_dim, max_action, action_func='sigmoid', unit_size=128):
        super(Actor, self).__init__()
        # 入力: 部分隔離状態(3次元) + 送電線拡張mu(2次元)
        self.l1 = nn.Linear(state_dim + codesign_params_dim, unit_size)
        self.l2 = nn.Linear(unit_size, unit_size)
        self.l3 = nn.Linear(unit_size, unit_size)
        self.l4 = nn.Linear(unit_size, action_dim) 
        
        self.max_action = max_action
        self.action_func = action_func

    def forward(self, state, codesign_params):
        inputs = torch.cat([state, codesign_params], dim=1)
        x = F.relu(self.l1(inputs))
        x = F.relu(self.l2(x))
        x = F.relu(self.l3(x))
        # 💡 Sigmoid/Tanh を廃止し、Linearの生の出力を clamp します。
        # これにより、境界（0や1）に張り付いても内部の勾配感度が100%維持され、
        # 100エピソード目の不連続な大爆発（サイン波）を内側から抑制します。
        #raw_action = self.l4(x)
        #action = torch.clamp(raw_action, min=0.0, max=1.0)
        
        #return self.max_action * action
        
        if self.action_func == 'sigmoid':
            return self.max_action * torch.sigmoid(self.l4(x))
        else:
            return self.max_action * torch.tanh(self.l4(x))

    def select_action(self, state, codesign_params):
        state_t = torch.FloatTensor(state.reshape(1, -1)).to(device)
        cp_t = torch.FloatTensor(np.array(codesign_params).reshape(1, -1)).to(device)
        return self.forward(state_t, cp_t).cpu().data.numpy().flatten()

class Critic(nn.Module):
    """
    【集中型 Critic】
    MADDPGの方針に基づき、訓練時のみ全員の全情報(51次元)＋全員の全行動＋muを入力して状態価値を高精度に評価する。
    """
    def __init__(self, total_state_dim, total_action_dim, codesign_params_dim, unit_size=128):
        super(Critic, self).__init__()
        #mf_action_dim = 1 + 3 + 1  
        self.l1 = nn.Linear(total_state_dim + total_action_dim + codesign_params_dim, unit_size*2)
        self.l2 = nn.Linear(unit_size * 2, unit_size * 2)
        self.l3 = nn.Linear(unit_size * 2, unit_size)
        self.l4 = nn.Linear(unit_size, 1)

    def forward(self, state, action, codesign_params):
        inputs = torch.cat([state, action, codesign_params], dim=1)
        x = F.relu(self.l1(inputs))
        x = F.relu(self.l2(x))
        x = F.relu(self.l3(x))
        
        return self.l4(x)

class ReplayMemory:
    def __init__(self, max_size, state_dim, action_dim, num_actors, codesign_params_dim):
        self.max_size = int(max_size)
        self.ptr = 0
        self.size = 0
        
        self.state = np.zeros((self.max_size, state_dim))
        self.action = np.zeros((self.max_size, action_dim * num_actors))
        self.next_state = np.zeros((self.max_size, state_dim))
        self.reward = np.zeros((self.max_size, num_actors))
        self.not_done = np.zeros((self.max_size, 1))
        self.codesign_params = np.zeros((self.max_size, codesign_params_dim))
        
    def add(self, state, joint_action, next_state, reward, done, codesign_params):
        self.state[self.ptr] = state
        self.action[self.ptr] = joint_action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.not_done[self.ptr] = 1. - done
        self.codesign_params[self.ptr] = codesign_params
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        
    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.state[ind]).to(device),
            torch.FloatTensor(self.action[ind]).to(device),
            torch.FloatTensor(self.next_state[ind]).to(device),
            torch.FloatTensor(self.reward[ind]).to(device),
            torch.FloatTensor(self.not_done[ind]).to(device),
            torch.FloatTensor(self.codesign_params[ind]).to(device)
        )