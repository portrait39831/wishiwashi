import random
import collections

class QLearning:
    def __init__(self):
        self.alpha = 0.2 #학습률
        self.gamma = 0.95 #할인율
        self.epsilon = 1.0 #엡실론
        self.epsilon_min = 0.05 #최소 엡실론
        self.epsilon_decay = 0.99995 #하이퍼 파라미터, 엡실론이 줄어들게 해서 갈 수록 탐험보다 활용이 많아지게 함

        self.board = [0] * 9
        self.q_table = collections.defaultdict(float)

    def available_action(board):
        available_action = []
        for i, v in enumerate(board): #index와 value를 동시에 뽑는 함수
            if v == 0:
                available_action.append(i)

        return available_action

    def judge_winner(board):
        win_lines = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]
        ]

        for a, b, c in win_lines:
            sum = board[a] + board[b] + board[c]

            if sum == 3:
                return 1
            elif sum == -3:
                return -1
            elif not 0 in board:
                return 0
            else:
                return None
    def choose_action(self, board, explore): #explore << False일 때 엡실론 값이 0이 되어 자기가 학습한 데이터만 온전히 사용하게 됨 (실전용)
        actions = self.available_action(board)

        if not actions:
            return None

        if explore and random.random() < self.epsilon: #탐험
            return random.choice(actions)
        
        else: #활용
            max_q_value = None

            for action in actions: #max Q 뽑기
                q_value = self.q_table(board, action)
                if max_q_value == None or max_q_value < q_value:
                    max_q_value = q_value

            best_actions = []
            for action in actions: #max Q를 뽑을 수 있는 행동 중에 자신이 할 행동 결정하기
                if (self.q_table(board, action) == max_q_value):
                    best_actions.append(action)
            return random.choice(best_actions)

    def update(self, state, action, reward, next_state, gameover):# Q 값을 업데이트하는 역할을 함(사실상 학습을 담당)
        #게임이 끝나면 다음 상황 자체가 없기 때문에 목표값을 뽑을 때 보상 값만 있으면 됨
        """
        Q(s, a) = Q(s, a) + alpha * (reward + gamma * Q(s+1, a) << 이 행동을 하고 나서 상대도 수를 둔 후에 내게 주어진 상황) - Q(s, a))
        reward + gamma * Q(s+1, a)가 목표값(target)임. 첫 수만에 극단적으로 보상을 주면 학습이 안되니까 보상 값을 세분화하는 역할
        """

        if gameover:
            target = reward
            self.q_table(state, action) = self.q_table(state, action) + self.alpha * (target - self.q_table(state, action))
        else:
            max_q_value = None
            
            for action in self.available_action(next_state): #max Q 뽑기
                q_value = self.q_table(next_state, action)
                if max_q_value == None or max_q_value < q_value:
                    max_q_value = q_value
                    
            target = reward + self.gamma * max_q_value
            self.q_table(state, action) = self.q_table(state, action) + self.alpha * (target - self.q_table(state, action))


    def train(self, episodes): #episodes만큼 반복 학습
        stats = {"win" : 0, "draw" : 0, "defeat" : 0}

        for ep in range(episodes):
            self.board = [0] * 9
            last_ai_state = None #업데이트 함수에 state로 들어가는 변수
            last_ai_action = None #업데이트 함수에 action으로 들어가는 변수

            ai_turn = (ep % 2 == 0) #선공과 후공을 번갈아가며 학습

            while True:
                win_judgement = self.judge_winner()

                if not win_judgement == None:
                    if win_judgement == 1:
                        self.stat["win"] += 1
                        self.update(last_ai_state, last_ai_action, 1, self.board, True)

                    elif win_judgement == -1:
                        self.stat["defeat"] += 1
                        self.update(last_ai_state, last_ai_action, -1, self.board, True)

                    elif win_judgement == 0:
                        self.stat["draw"] += 1
                        self.update(last_ai_state, last_ai_action, 0, self.board, True)

                if ai_turn:
                    if last_ai_action is not None: 
                    #ai의 턴일 때, 그리고 ai가 예전에 둔 수가 존재하는지(처음 둘 때에는 예전 상황이 없어서 업데이트를 시킬 수가 없음)
                        self.update(last_ai_state, last_ai_action, 0, self.board, False)
                        #내가 예전에 뒀던 상태에서 수를 두고 현재 내가 다시 받은 상태를 그 수에 대한 미래 상태라고 보고 업데이트를 하는 거임
                
                    action = self.choose_action(self.board, True)
                    
                    last_ai_state = tuple(self.board)
                    last_ai_action = action

                    self.board[action] = 1

                    ai_turn = False


                    


