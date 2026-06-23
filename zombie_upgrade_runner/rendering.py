"""Pillow rendering helpers for gameplay GIFs and videos."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from zombie_upgrade_runner.env import (
    EMPTY,
    HARMFUL_ITEM,
    HEALTH_BONUS,
    HEALTH_GATE,
    HEALTH_MULTIPLIER,
    ITEM_NAMES,
    POWER_BONUS,
    POWER_GATE,
    POWER_MULTIPLIER,
    RECRUIT_BONUS,
    RISKY_POWER_BONUS,
    SQUAD_BONUS,
    SQUAD_GATE,
    SQUAD_MULTIPLIER,
    ZombieUpgradeRunnerEnv,
)


COLORS = {
    EMPTY: (38, 42, 48),
    POWER_BONUS: (229, 57, 53),
    HEALTH_BONUS: (67, 160, 71),
    SQUAD_BONUS: (30, 136, 229),
    HARMFUL_ITEM: (245, 124, 0),
    POWER_GATE: (251, 140, 0),
    HEALTH_GATE: (46, 125, 50),
    SQUAD_GATE: (21, 101, 192),
    RISKY_POWER_BONUS: (198, 40, 40),
    RECRUIT_BONUS: (25, 118, 210),
    POWER_MULTIPLIER: (173, 20, 87),
    HEALTH_MULTIPLIER: (0, 121, 107),
    SQUAD_MULTIPLIER: (63, 81, 181),
}

ITEM_VALUES = {
    POWER_BONUS: "+1",
    HEALTH_BONUS: "+1",
    SQUAD_BONUS: "+1",
    HARMFUL_ITEM: "-2",
    RISKY_POWER_BONUS: "+3",
    RECRUIT_BONUS: "+2",
    POWER_MULTIPLIER: "2x",
    HEALTH_MULTIPLIER: "1.5x",
    SQUAD_MULTIPLIER: "2x",
}


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    center: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    draw.text((center[0] - text_w / 2, center[1] - text_h / 2 - 1), text, fill=fill, font=font)


def render_frame(env: ZombieUpgradeRunnerEnv, title: str = "DQN Agent") -> Image.Image:
    """Render the current environment state as a Pillow image."""

    cell = 62
    margin = 24
    side_panel = 360
    width_px = env.width * cell + margin * 2 + side_panel
    height_px = env.height * cell + margin * 2
    image = Image.new("RGB", (width_px, height_px), (18, 21, 25))
    draw = ImageDraw.Draw(image)
    title_font = _font(22)
    text_font = _font(15)
    value_font = _font(17)
    small_font = _font(12)

    road_x0 = margin - 6
    road_y0 = margin - 6
    road_x1 = margin + env.width * cell - 8
    road_y1 = margin + env.height * cell - 8
    draw.rounded_rectangle(
        (road_x0, road_y0, road_x1, road_y1),
        radius=14,
        fill=(29, 33, 39),
        outline=(76, 85, 98),
        width=2,
    )

    for row in range(env.height):
        for col in range(env.width):
            x0 = margin + col * cell
            y0 = margin + row * cell
            x1 = x0 + cell - 8
            y1 = y0 + cell - 8
            item = int(env.grid[row, col])
            lane_fill = (42, 48, 56) if col % 2 == 0 else (35, 40, 48)
            draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill=lane_fill)

            if item in (POWER_GATE, HEALTH_GATE, SQUAD_GATE):
                draw.rounded_rectangle((x0, y0 + 8, x1, y1 - 8), radius=6, fill=COLORS[item])
            elif item != EMPTY:
                cx = x0 + (cell - 8) // 2
                cy = y0 + (cell - 8) // 2
                if item == HARMFUL_ITEM:
                    draw.polygon(
                        [(cx, cy - 19), (cx - 20, cy + 18), (cx + 20, cy + 18)],
                        fill=COLORS[item],
                        outline=(220, 220, 220),
                    )
                else:
                    draw.rounded_rectangle(
                        (cx - 22, cy - 20, cx + 22, cy + 20),
                        radius=10,
                        fill=COLORS.get(item, (90, 90, 90)),
                        outline=(245, 245, 245),
                        width=2,
                    )
                value = ITEM_VALUES.get(item)
                if value is not None:
                    _draw_centered_text(draw, (cx, cy), value, value_font, (255, 255, 255))

    player_x0 = margin + env.player_x * cell
    player_y0 = margin + env.player_row * cell
    px = player_x0 + (cell - 8) // 2
    py = player_y0 + (cell - 8) // 2
    draw.ellipse((px - 16, py - 24, px + 16, py + 8), fill=(156, 83, 255), outline=(236, 225, 255), width=2)
    draw.rounded_rectangle(
        (px - 20, py + 2, px + 20, py + 25),
        radius=8,
        fill=(103, 58, 183),
        outline=(236, 225, 255),
        width=2,
    )
    draw.text((px - 5, py - 10), "A", fill=(255, 255, 255), font=text_font)

    panel_x = margin + env.width * cell + 24
    next_gate = env.get_next_gate()
    episode_limit = env.final_challenge_start + env.final_challenge_length if env.final_challenge else env.max_steps
    draw.rounded_rectangle(
        (panel_x - 18, margin - 6, width_px - margin, height_px - margin),
        radius=14,
        fill=(27, 31, 38),
        outline=(74, 84, 99),
        width=2,
    )

    lines = [
        title,
        "",
        f"Step: {env.step_count}/{episode_limit}",
        f"Power: {env.power}",
        f"Health: {env.health}",
        f"Squad: {env.squad}",
        f"Gates: {env.passed_gates}",
        f"Enemies: {env.final_enemies_passed}",
        f"Reward: {env.total_reward:.2f}",
        "",
    ]
    if env._in_final_challenge():
        lines.extend(
            [
                "Final challenge:",
                f"Type: {env._current_enemy_type()}",
                f"Strength: {env._current_enemy_strength()}",
            ]
        )
    else:
        lines.append("Next gate:")
        if next_gate is None:
            lines.append("None")
        else:
            lines.append(f"{ITEM_NAMES[int(next_gate['type'])]} >= {int(next_gate['threshold'])}")
            lines.append(f"at step {int(next_gate['step'])}")

    y = margin
    for i, line in enumerate(lines):
        font = title_font if i == 0 else text_font
        fill = (248, 250, 252) if i == 0 else (218, 226, 236)
        draw.text((panel_x, y), line, fill=fill, font=font)
        y += 30 if i == 0 else 24

    legend_y = max(y + 18, height_px - margin - 142)
    legend = [
        (POWER_BONUS, "+1 Power"),
        (HEALTH_BONUS, "+1 Health"),
        (SQUAD_BONUS, "+1 Squad"),
        (RISKY_POWER_BONUS, "+3 Risk"),
        (HARMFUL_ITEM, "-2 Damage"),
    ]
    draw.text((panel_x, legend_y), "Items", fill=(248, 250, 252), font=text_font)
    legend_y += 24
    for item, label in legend:
        draw.rounded_rectangle(
            (panel_x, legend_y, panel_x + 18, legend_y + 18),
            radius=5,
            fill=COLORS[item],
            outline=(232, 238, 247),
            width=1,
        )
        draw.text((panel_x + 28, legend_y - 1), label, fill=(218, 226, 236), font=small_font)
        legend_y += 23

    return image
