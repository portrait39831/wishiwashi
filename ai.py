import random
from collections import defaultdict


class TicTacToeQLearning:
    def __init__(
        self,
        alpha: float = 0.2, #학습률
        gamma: float = 0.95, #할인율(목표값 만들 때 사용)
        epsilon: float = 1.0, #행동 선택 전략(Epsilon-Greedy) 엡실론만큼 무작위 탐색(탐험), 나머지는 합법적인 수 중 max_q_value에 의해 행동(활용)
        epsilon_min: float = 0.05, #최소 엡실론 값
        epsilon_decay: float = 0.99995, #하이퍼 파라미터. 엡실론이 줄어드는 양. 점점 활용이 많아지게 함
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_values = defaultdict(float) #Q테이블

    @staticmethod
    def empty_board():
        # 0: 빈칸, 1: AI, -1: 플레이어
        return (0,) * 9

    @staticmethod
    def available_actions(board):
        return [i for i, v in enumerate(board) if v == 0]

    @staticmethod
    def check_winner(board):
        # 1: AI 승리, -1: 플레이어 승리, 0: 무승부, None: 진행 중
        lines = [
            (0, 1, 2), (3, 4, 5), (6, 7, 8),
            (0, 3, 6), (1, 4, 7), (2, 5, 8),
            (0, 4, 8), (2, 4, 6),
        ]
        for a, b, c in lines:
            s = board[a] + board[b] + board[c]
            if s == 3:
                return 1
            if s == -3:
                return -1
        if 0 not in board:
            return 0
        return None

    def choose_action(self, board, explore: bool = True):
        actions = self.available_actions(board)
        if not actions:
            return None

        if explore and random.random() < self.epsilon:
            return random.choice(actions)

        best_q = max(self.q_values[(board, a)] for a in actions)
        best_actions = [a for a in actions if self.q_values[(board, a)] == best_q]
        return random.choice(best_actions)

    def update_q(self, state, action, reward, next_state, done):
        current_q = self.q_values[(state, action)]
        if done:
            target = reward
        else:
            next_actions = self.available_actions(next_state)
            max_next_q = max((self.q_values[(next_state, a)] for a in next_actions), default=0.0)
            target = reward + self.gamma * max_next_q
        self.q_values[(state, action)] = current_q + self.alpha * (target - current_q)

    def train(self, episodes: int = 150_000):
        stats = {"win": 0, "draw": 0, "loss": 0}

        for ep in range(episodes):
            board = self.empty_board()
            ai_turn = (ep % 2 == 0)
            last_ai_state = None
            last_ai_action = None

            while True:
                winner = self.check_winner(board)
                if winner is not None:
                    if winner == 1:
                        stats["win"] += 1
                        if last_ai_state is not None:
                            self.update_q(last_ai_state, last_ai_action, 1.0, board, True)
                    elif winner == -1:
                        stats["loss"] += 1
                        if last_ai_state is not None:
                            self.update_q(last_ai_state, last_ai_action, -1.0, board, True)
                    else:
                        stats["draw"] += 1
                        if last_ai_state is not None:
                            self.update_q(last_ai_state, last_ai_action, 0.2, board, True)
                    break

                if ai_turn:
                    if last_ai_state is not None:
                        self.update_q(last_ai_state, last_ai_action, 0.0, board, False)

                    action = self.choose_action(board, explore=True)
                    last_ai_state = board
                    last_ai_action = action

                    lst = list(board)
                    lst[action] = 1
                    board = tuple(lst)
                    ai_turn = False
                else:
                    opp_actions = self.available_actions(board)
                    opp_action = self._opponent_move(board, opp_actions)
                    lst = list(board)
                    lst[opp_action] = -1
                    board = tuple(lst)
                    ai_turn = True

            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return stats

    @staticmethod
    def _opponent_move(board, actions):
        if random.random() < 0.25:
            lines = [
                (0, 1, 2), (3, 4, 5), (6, 7, 8),
                (0, 3, 6), (1, 4, 7), (2, 5, 8),
                (0, 4, 8), (2, 4, 6),
            ]
            for a, b, c in lines:
                vals = [board[a], board[b], board[c]]
                idxs = [a, b, c]
                if vals.count(-1) == 2 and vals.count(0) == 1:
                    return idxs[vals.index(0)]
            for a, b, c in lines:
                vals = [board[a], board[b], board[c]]
                idxs = [a, b, c]
                if vals.count(1) == 2 and vals.count(0) == 1:
                    return idxs[vals.index(0)]
        return random.choice(actions)


def print_board(board):
    symbols = {1: "O", -1: "X", 0: "."}
    print("\n좌표: 0 1 2 / 3 4 5 / 6 7 8")
    for r in range(3):
        print("  " + " ".join(symbols[board[3 * r + c]] for c in range(3)))
    print()


def play_session(agent: TicTacToeQLearning):
    while True:
        choice = input("선공을 하시겠습니까? (y: 내가 선공, n: AI 선공, q: 종료): ").strip().lower()
        if choice == "q":
            print("게임을 종료합니다.")
            break
        if choice not in ("y", "n"):
            print("y, n, q 중 하나를 입력하세요.")
            continue

        human_turn = (choice == "y")
        board = agent.empty_board()
        print("당신은 X, AI는 O 입니다. 빈칸 번호(0~8)를 입력하세요.")

        while True:
            print_board(board)
            winner = agent.check_winner(board)
            if winner is not None:
                if winner == 1:
                    print("결과: AI(O) 승리!")
                elif winner == -1:
                    print("결과: 당신(X) 승리!")
                else:
                    print("결과: 무승부!")
                break

            if human_turn:
                valid = agent.available_actions(board)
                while True:
                    raw = input(f"당신의 차례 {valid}: ").strip()
                    if raw.isdigit() and int(raw) in valid:
                        move = int(raw)
                        break
                    print("올바른 빈칸 번호를 입력하세요.")
                lst = list(board)
                lst[move] = -1
                board = tuple(lst)
                human_turn = False
            else:
                move = agent.choose_action(board, explore=False)
                print(f"AI가 {move}번 칸에 두었습니다.")
                lst = list(board)
                lst[move] = 1
                board = tuple(lst)
                human_turn = True


if __name__ == "__main__":
    print("Q-학습 에이전트 훈련 중...")
    ai = TicTacToeQLearning()
    stats = ai.train(episodes=990_000)
    print(f"훈련 완료! -> 승: {stats['win']}, 무: {stats['draw']}, 패: {stats['loss']}")
    play_session(ai)