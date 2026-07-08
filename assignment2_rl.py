import numpy as np
import random
import matplotlib.pyplot as plt

# -------------------------
# ENVIRONMENT
# -------------------------

class GridWorld:

    ACTIONS = [0,1,2,3] # up down left right

    def __init__(self,size=5):

        self.size = size
        self.start = (0,0)
        self.goal = (size-1,size-1)

    def reset(self):
        return self.start

    def step(self,state,action):

        x,y = state

        if action == 0: x=max(x-1,0)
        if action == 1: x=min(x+1,self.size-1)
        if action == 2: y=max(y-1,0)
        if action == 3: y=min(y+1,self.size-1)

        next_state=(x,y)

        if next_state==self.goal:
            return next_state,10,True

        return next_state,-1,False


# -------------------------
# POLICY
# -------------------------

def epsilon_greedy(Q,state,epsilon):

    if random.random()<epsilon:
        return random.randint(0,3)

    values=[Q[(state,a)] for a in range(4)]
    return np.argmax(values)


# -------------------------
# MONTE CARLO PREDICTION
# -------------------------

def monte_carlo_prediction(env,episodes=500,gamma=0.9):

    V={}
    returns={}
    rewards=[]

    for i in range(env.size):
        for j in range(env.size):
            V[(i,j)]=0
            returns[(i,j)]=[]

    for ep in range(episodes):

        episode=[]
        state=env.reset()
        done=False
        total_reward=0

        while not done:

            action=random.randint(0,3)
            next_state,reward,done=env.step(state,action)

            episode.append((state,reward))
            total_reward+=reward
            state=next_state

        rewards.append(total_reward)

        G=0
        for t in reversed(range(len(episode))):

            s,r=episode[t]
            G=gamma*G+r

            returns[s].append(G)
            V[s]=np.mean(returns[s])

    return V,rewards


# -------------------------
# TD(0)
# -------------------------

def td0(env,episodes=500,alpha=0.1,gamma=0.9):

    V={}
    rewards=[]

    for i in range(env.size):
        for j in range(env.size):
            V[(i,j)]=0

    for ep in range(episodes):

        state=env.reset()
        done=False
        total_reward=0

        while not done:

            action=random.randint(0,3)
            next_state,reward,done=env.step(state,action)

            V[state]+=alpha*(reward+gamma*V[next_state]-V[state])

            state=next_state
            total_reward+=reward

        rewards.append(total_reward)

    return V,rewards


# -------------------------
# TD LAMBDA
# -------------------------

def td_lambda(env,episodes=500,alpha=0.1,gamma=0.9,lmbda=0.8):

    V={}
    rewards=[]

    for i in range(env.size):
        for j in range(env.size):
            V[(i,j)]=0

    for ep in range(episodes):

        E={s:0 for s in V}

        state=env.reset()
        done=False
        total_reward=0

        while not done:

            action=random.randint(0,3)
            next_state,reward,done=env.step(state,action)

            delta=reward+gamma*V[next_state]-V[state]

            E[state]+=1

            for s in V:
                V[s]+=alpha*delta*E[s]
                E[s]*=gamma*lmbda

            state=next_state
            total_reward+=reward

        rewards.append(total_reward)

    return V,rewards


# -------------------------
# SARSA
# -------------------------

def sarsa(env,episodes=1000,alpha=0.1,gamma=0.9,epsilon=0.1):

    Q={}
    rewards=[]

    for i in range(env.size):
        for j in range(env.size):
            for a in range(4):
                Q[((i,j),a)]=0

    for ep in range(episodes):

        state=env.reset()
        action=random.randint(0,3)

        done=False
        total_reward=0

        while not done:

            next_state,reward,done=env.step(state,action)
            next_action=epsilon_greedy(Q,next_state,epsilon)

            Q[(state,action)]+=alpha*(reward+gamma*Q[(next_state,next_action)]-Q[(state,action)])

            state=next_state
            action=next_action

            total_reward+=reward

        rewards.append(total_reward)

    return Q,rewards


# -------------------------
# SARSA LAMBDA
# -------------------------

def sarsa_lambda(env,episodes=1000,alpha=0.1,gamma=0.9,lmbda=0.8,epsilon=0.1):

    Q={}
    rewards=[]

    for i in range(env.size):
        for j in range(env.size):
            for a in range(4):
                Q[((i,j),a)]=0

    for ep in range(episodes):

        E={k:0 for k in Q}

        state=env.reset()
        action=random.randint(0,3)

        done=False
        total_reward=0

        while not done:

            next_state,reward,done=env.step(state,action)
            next_action=epsilon_greedy(Q,next_state,epsilon)

            delta=reward+gamma*Q[(next_state,next_action)]-Q[(state,action)]

            E[(state,action)]+=1

            for k in Q:
                Q[k]+=alpha*delta*E[k]
                E[k]*=gamma*lmbda

            state=next_state
            action=next_action

            total_reward+=reward

        rewards.append(total_reward)

    return Q,rewards


# -------------------------
# TRAINING
# -------------------------

env=GridWorld()

print("Training Monte Carlo")
_,mc_rewards=monte_carlo_prediction(env)

print("Training TD(0)")
_,td_rewards=td0(env)

print("Training TD Lambda")
_,tdl_rewards=td_lambda(env)

print("Training SARSA")
_,sarsa_rewards=sarsa(env)

print("Training SARSA Lambda")
_,sarsal_rewards=sarsa_lambda(env)


# -------------------------
# PLOT RESULTS
# -------------------------

plt.figure(figsize=(10,6))

plt.plot(mc_rewards,label="Monte Carlo")
plt.plot(td_rewards,label="TD(0)")
plt.plot(tdl_rewards,label="TD Lambda")
plt.plot(sarsa_rewards,label="SARSA")
plt.plot(sarsal_rewards,label="SARSA Lambda")

plt.xlabel("Episodes")
plt.ylabel("Reward")
plt.title("Learning Curves Comparison")

plt.legend()

plt.show()

print("Assignment execution complete")