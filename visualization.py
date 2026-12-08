
import pygame
import torch
import numpy as np

from environment import FrozenLakeEnvironment
from dqn_agent import DQNAgent


# ==========================================
# 1. INITIALIZATION
# ==========================================

pygame.init()

WIDTH = 600
HEIGHT = 700

ROWS = 4
COLS = 4

CELL_SIZE = 120

GRID_WIDTH = COLS * CELL_SIZE
GRID_HEIGHT = ROWS * CELL_SIZE

START_X = (WIDTH - GRID_WIDTH) // 2
START_Y = 100

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Frozen Lake - DQN Agent")

clock = pygame.time.Clock()

font = pygame.font.SysFont("Arial", 24)
small_font = pygame.font.SysFont("Arial", 18)


# ==========================================
# 2. COLORS
# ==========================================

WHITE = (255, 255, 255)
BLACK = (20, 20, 20)
BLUE = (80, 170, 230)
DARK_BLUE = (35, 100, 160)
RED = (220, 70, 70)
GREEN = (60, 180, 90)
YELLOW = (255, 210, 60)
GRAY = (210, 210, 210)


# ==========================================
# 3. ENVIRONMENT AND MODEL
# ==========================================

game = FrozenLakeEnvironment()

agent = DQNAgent(
    game.state_size,
    game.action_size
)

agent.model.load_state_dict(
    torch.load(
        "dqn_frozenlake.pth",
        map_location="cpu"
    )
)

agent.model.eval()

agent.epsilon = 0.15


# ==========================================
# 4. FROZEN LAKE MAP
# ==========================================

lake_map = [
    ["S", "F", "F", "F"],
    ["F", "H", "F", "H"],
    ["F", "F", "F", "H"],
    ["H", "F", "F", "G"]
]


# ==========================================
# 5. DRAW GRID
# ==========================================

def draw_grid(current_state):

    for row in range(ROWS):

        for col in range(COLS):

            x = START_X + col * CELL_SIZE
            y = START_Y + row * CELL_SIZE

            cell = lake_map[row][col]

            if cell == "S":
                color = GREEN

            elif cell == "H":
                color = RED

            elif cell == "G":
                color = YELLOW

            else:
                color = BLUE

            pygame.draw.rect(
                screen,
                color,
                (x, y, CELL_SIZE, CELL_SIZE)
            )

            pygame.draw.rect(
                screen,
                WHITE,
                (x, y, CELL_SIZE, CELL_SIZE),
                3
            )

            if cell == "S":
                text = font.render("START", True, BLACK)

            elif cell == "H":
                text = font.render("HOLE", True, WHITE)

            elif cell == "G":
                text = font.render("GOAL", True, BLACK)

            else:
                text = font.render("ICE", True, WHITE)

            screen.blit(
                text,
                (x + 30, y + 45)
            )

    # Draw agent
    row = current_state // COLS
    col = current_state % COLS

    center_x = START_X + col * CELL_SIZE + CELL_SIZE // 2
    center_y = START_Y + row * CELL_SIZE + CELL_SIZE // 2

    pygame.draw.circle(
        screen,
        DARK_BLUE,
        (center_x, center_y),
        23
    )


# ==========================================
# 6. DISPLAY INFORMATION
# ==========================================

def draw_information(episode, total_reward, status):

    title = font.render(
        "FROZEN LAKE - DEEP Q LEARNING",
        True,
        BLACK
    )

    screen.blit(title, (65, 25))

    episode_text = small_font.render(
        f"Episode: {episode}",
        True,
        BLACK
    )

    reward_text = small_font.render(
        f"Reward: {total_reward}",
        True,
        BLACK
    )

    status_text = small_font.render(
        f"Status: {status}",
        True,
        BLACK
    )

    screen.blit(episode_text, (80, 610))
    screen.blit(reward_text, (250, 610))
    screen.blit(status_text, (80, 645))


# ==========================================
# 7. MAIN GAME LOOP
# ==========================================

episode = 1
total_reward = 0

state = game.reset()

running = True
episode_finished = False

while running:

    screen.fill(WHITE)

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

    if not episode_finished:

        action = agent.select_action(
            state,
            training=True
        )

        next_state, reward, done = game.step(action)

        state = next_state
        total_reward += reward

        if done:
            episode_finished = True

    if episode_finished:

        status = "SUCCESS" if total_reward > 0 else "FAILED"

    else:
        status = "RUNNING"

    draw_grid(state)

    draw_information(
        episode,
        total_reward,
        status
    )

    pygame.display.update()

    if episode_finished:

        pygame.time.wait(1500)

        episode += 1

        state = game.reset()
        total_reward = 0

        episode_finished = False

    clock.tick(2)


# ==========================================
# 8. CLEANUP
# ==========================================

game.close()
pygame.quit()
