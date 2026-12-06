import random
import math

class Game:
    def __init__(self):
        self.board = [" "] * 9

    def get_board(self):
        return self.board

    def win_judgement(self):
        win_lines = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]
        ]

        for line in win_lines:
            if self.board[line[0]] == self.board[line[1]] == self.board[line[2]] != " ":
                return True
        return False

    def get_available_placement(self):
        available_placement = []

        for i, placement in enumerate(self.board):
            if placement == " ":
                available_placement.append(i)
        return available_placement
    
    def place(self, action, letter):
        self.board[action] = letter
    
    def display_board(self):
        return f"{self.board[0]} {self.board[1]} {self.board[2]}\n{self.board[3]} {self.board[4]} {self.board[5]}\n{self.board[6]} {self.board[7]} {self.board[8]}"

class QLearningAI:
    def __init__(self):
        self.q_table = {}
        self.epsilon = 0.5 #행동 선택 전략(Epsilon-Greedy) 엡실론만큼 무작위 탐색(탐험), 나머지는 합법적인 수 중 max_q_value에 의해 행동(활용)
        self.gamma = 0.9 #할인율 <<< 결과에서 멀어질 수록 가중치가 낮아지게 함
        self.alpha = 0.1 #학습률 <<< 무작위 결과에 학습이 편향되지 않게 보정해주는 역할을 함. 작으면 시간 오래 걸리고 크면 학습이 제대로 안 됨
        self.hyperparemeter = 0.9995 #초반엔 이것저것 넓게 시험해 보고, 후반엔 배운 대로 실력을 다듬기 위해서 엡실론을 조정하는 하이퍼파라미터가 필요합니다. by gemini

    def record_new_board(self, board):
        if board not in self.q_table:
            self.q_table[board] = [0] * 9

    def action(self, board, available_placement):
        r = random.random()

        if (r <= self.epsilon):
            action = available_placement[random.randrange(len(available_placement))]

        else:
            q_value = -math.inf

            for placement in available_placement:
                if self.q_table[board][placement]  > q_value:
                    q_value = self.q_table[board][placement]
                    action = placement

                elif self.q_table[board][placement]  == q_value:
                    q_value = self.q_table[board][placement]
                    if random.random() < 0.5:
                        action = placement
        return action

    def update(self, prev_board, prev_action, next_board, reward):

        if reward == 1.0:
            target = 1.0
        elif reward == -1.0:
            target = -1.0
        elif reward == 0.0:
            target = 0.0
        else:
            max_q_value = -math.inf

            for q_value in self.q_table[next_board]:
                if max_q_value <= q_value:
                    max_q_value = q_value

            target = 0.0 + self.gamma * max_q_value  #보상 + 할인율(gamma)) * 다음 상황에서 Q값의 최댓값
#게임 중간에는 최종 목표(1.0) 대신 "지금 단계에서 당장 믿을 만한 중간 기준점"이 필요한데, 이걸 강화학습에서 목표값(Target)이라고 부릅니다. by gemini

        self.q_table[prev_board][prev_action] = self.q_table[prev_board][prev_action] + self.alpha * (target -  self.q_table[prev_board][prev_action])

        if (self.epsilon == 0.1):
            self.hyperparemeter = 0
        else:
            self.epsilon = self.epsilon * self.hyperparameter


ai = QLearningAI() #Q-러닝 클래스 객체
letter = 0
ai.record_new_board([0] * 9)
for episode in range(10000):
    game = Game() #Game 클래스 객체
    reward = '' #진행중이라는 표시. 0이 비긴거임

    while len(game.get_available_placement()) != 0:
        prev_board = game.get_board()
        prev_action = ai.action(game.get_board(), game.get_available_placement(game.get_board()))
        game.place(prev_action, "O" if letter % 2 == 0 else "X") 
        #파이썬에는 삼항연산자 없음....

        ai.record_new_board(game.get_board())

        next_board = game.get_board()
        if game.win_judgement():
            ai.update(prev_board)
        letter += 1