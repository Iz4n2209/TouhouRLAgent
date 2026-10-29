import numpy as np
import pygame

WIDTH = 400
HEIGHT = 500
PLAYER_SPEED = 4.0      # pixels per step (not per second)
PLAYER_RADIUS = 3
BULLET_RADIUS = 5
ENEMY_ORIGIN = np.array([WIDTH / 2, 40], dtype=np.float32)
SHOOT_INTERVAL = 8      # fire a bullet every 8 steps


# The 9 possible actions: each is a displacement (dx, dy)
# Action 0 = idle, 1 = left, 2 = right, 3 = up, 4 = down
ACTIONS = np.array([
    [0, 0],     # Default
    [-1, 0],    # LEFT
    [1, 0],     # RIGHT
    [0, -1],    # UP
    [0, 1],     # DOWN
    [1, 1],
    [-1, 1],
    [1, -1],
    [-1, -1]
], dtype=np.float32)

ACTIONS[5:] /= np.sqrt(2)


class Game:
    def __init__(self):
        self.screen = None   # created only when render() is called
        self.bullet_positions = None  # shape (N, 2): [[x1, y1], [x2, y2], ...]
        self.bullet_velocities = None  # shape (N, 2): [[vx1, vy1], [vx2, vy2], ...]
        self.reset()

    def reset(self):
        self.player_position = np.array([WIDTH / 2, HEIGHT - 60], dtype=np.float32)
        self.bullet_positions = np.zeros((0, 2), dtype=np.float32)
        self.bullet_velocities = np.zeros((0, 2), dtype=np.float32)
        self.step_count = 0    # step counter

    def shoot(self):
        displacement = self.player_position - ENEMY_ORIGIN
        direction = displacement / np.linalg.norm(displacement)
        speed = np.random.uniform(2.0, 4.0)
        self.bullet_positions = np.vstack([self.bullet_positions, ENEMY_ORIGIN])
        self.bullet_velocities = np.vstack([self.bullet_velocities, speed * direction])

    def step(self, action) -> bool:
        # --- Player ---
        self.player_position += ACTIONS[action] * PLAYER_SPEED
        self.player_position = np.clip(
            self.player_position,
            [PLAYER_RADIUS, PLAYER_RADIUS],
            [WIDTH - PLAYER_RADIUS, HEIGHT - PLAYER_RADIUS],
        )

        # --- Enemy ---
        self.step_count += 1
        if self.step_count % SHOOT_INTERVAL == 0:
            self.shoot()

        # --- Bullets ---
        self.bullet_positions += self.bullet_velocities
        
        bullet_x = self.bullet_positions[:, 0]
        bullet_y = self.bullet_positions[:, 1]
        
        in_bounds = (
            (bullet_x > -20)
            & (bullet_x < WIDTH + 20)
            & (bullet_y > -20)
            & (bullet_y < HEIGHT + 20)
        )
        
        self.bullet_positions = self.bullet_positions[in_bounds]
        self.bullet_velocities = self.bullet_velocities[in_bounds]

        # --- Collision ---
        distances = np.linalg.norm(self.bullet_positions - self.player_position, axis=1)
        hit = np.any(distances < PLAYER_RADIUS + BULLET_RADIUS)

        return bool(hit)

    def render(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            self.clock = pygame.time.Clock()
        pygame.event.pump()   # keep the window responsive so Windows does not mark it as unresponsive
        self.screen.fill((0, 0, 0))
        for bullet_position in self.bullet_positions:
            pygame.draw.circle(self.screen, (255, 80, 80), bullet_position.astype(int), BULLET_RADIUS)
        pygame.draw.circle(
            surface=self.screen,
            color=(255, 255, 255),
            center=self.player_position.astype(int),
            radius=PLAYER_RADIUS,
        )
        pygame.display.flip()
        self.clock.tick(60)


# Claude test code
if __name__ == "__main__":
    import random
    game = Game()
    for _ in range(3000):
        action = random.randint(0, 8)
        hit = game.step(action)
        game.render()
        if hit:
            print("Hit! Restarting.")
            game.reset()