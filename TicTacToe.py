import random
import math

class Game:
    def __init__(self):
        self.board = [" "] * 9

    def get_board(self):
        return "".join(self.board)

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
        self.hyperparameter = 0.9995 #초반엔 이것저것 넓게 시험해 보고, 후반엔 배운 대로 실력을 다듬기 위해서 엡실론을 조정하는 하이퍼파라미터가 필요합니다. by gemini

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

    def update(self, history, reward):
        prev_board = history[0]
        prev_action = history[1]
        next_board = history[2]
        next_available_board = history[3]

        if prev_board == '' or next_board == '':
            return

        if not next_available_board:
            max_q_value = 0
        else:
            max_q_value = -math.inf

            for next_q_value in self.q_table[next_board]:
                if max_q_value <= next_q_value:
                    max_q_value = next_q_value

        target = reward + self.gamma * max_q_value  #보상 + 할인율(gamma)) * 다음 상황에서 Q값의 최댓값
#게임 중간에는 최종 목표(1.0) 대신 "지금 단계에서 당장 믿을 만한 중간 기준점"이 필요한데, 이걸 강화학습에서 목표값(Target)이라고 부릅니다. by gemini

        prev_q_value = self.q_table[prev_board][prev_action]
        self.q_table[prev_board][prev_action] = prev_q_value + self.alpha * (target - prev_q_value)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon * self.hyperparameter, 0.1)


ai = QLearningAI() #Q-러닝 클래스 객체
for episode in range(10000):
    game = Game() #Game 클래스 객체
    history_O = [''] * 4
    history_X = [''] * 4

    history_O[0] = [" "] * 9
    ai.record_new_board(game.get_board())

    while True:
        history_X[0] = str(history_X[2])

        prev_action = int(ai.action(game.get_board(), game.get_available_placement()))
        history_O[1] = prev_action

        game.place(prev_action, "O")
        ai.record_new_board(game.get_board())

        history_X[2] = str(game.get_board())
        history_X[3] = tuple(game.get_available_placement())

        if game.win_judgement():
            ai.update(history_O, 1.0)
            ai.update(history_X, -1.0)
            break
        elif not game.get_available_placement():
            ai.update(history_O, 0.0)
            ai.update(history_X, 0.0)
            break
        else:
            ai.update(history_O, 0.0)
            ai.update(history_X, 0.0)

        history_O[0] = str(history_X[2])

        prev_action = int(ai.action(game.get_board(), game.get_available_placement()))
        history_X[1] = prev_action

        game.place(prev_action, "X")
        ai.record_new_board(game.get_board())

        history_O[2] = str(game.get_board())
        history_O[3] = tuple(game.get_available_placement())

        if game.win_judgement():
            ai.update(history_X, 1.0)
            ai.update(history_O, -1.0)
            break
        elif not game.get_available_placement():
            ai.update(history_O, 0.0)
            ai.update(history_X, 0.0)
            break
        else:
            ai.update(history_X, 0.0)
            ai.update(history_O, 0.0)
        ai.decay_epsilon()


        #일단 급한데로 딸깍

        # --- 학습 완료 후 직접 대결 코드 ---
ai.epsilon = 0.0  # 탐험 끄고 배운 대로만 두기
game = Game()

print("칸 번호: 0 1 2 / 3 4 5 / 6 7 8")

while True:
    # 1. AI 선공 (O)
    ai_move = ai.action(game.get_board(), game.get_available_placement())
    game.place(ai_move, "O")
    print(f"\n[AI가 {ai_move}번에 둠]")
    print(game.display_board())

    if game.win_judgement():
        print("AI 승리!")
        break
    if not game.get_available_placement():
        print("무승부!")
        break

    # 2. 사람 후공 (X)
    avail = game.get_available_placement()
    while True:
        user_move = int(input(f"\n놓을 칸 번호 선택 {avail}: "))
        if user_move in avail:
            break
        print("빈 칸 번호를 입력하세요.")

    game.place(user_move, "X")
    print(game.display_board())

    if game.win_judgement():
        print("사람 승리!")
        break
    if not game.get_available_placement():
        print("무승부!")
        break