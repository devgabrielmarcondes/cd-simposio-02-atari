from __future__ import annotations

import argparse

from ai.dqn.evaluator import evaluate_checkpoint
from ai.dqn.inference import play
from ai.dqn.plots import plot_training
from ai.dqn.trainer import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Atari Breakout com DQN")
    parser.add_argument("--mode", choices=("train", "play", "evaluate", "random", "plot"), default="train")
    parser.add_argument("--model", type=str, default=None, help="Caminho para um checkpoint .pth")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint inicial para continuar treinando")
    parser.add_argument("--episodes", type=int, default=None, help="Sobrescreve o numero de episodios do config")
    parser.add_argument("--plot-name", type=str, default=None, help="Nome personalizado para o PNG em modo plot")
    parser.add_argument("--output", type=str, default=None, help="Caminho completo de saida para o PNG em modo plot")
    render_group = parser.add_mutually_exclusive_group()
    render_group.add_argument("--render", action="store_true", help="Forca renderizacao visual")
    render_group.add_argument("--no-render", action="store_true", help="Forca execucao sem abrir a janela do Pygame")
    args = parser.parse_args()

    if args.mode == "train":
        render_override = True if args.render else False if args.no_render else None
        train(episodes_override=args.episodes, render_override=render_override, resume_model_path=args.resume)
    elif args.mode == "play":
        play(model_path=args.model)
    elif args.mode == "evaluate":
        evaluate_checkpoint(args.model, episodes_override=args.episodes, render=args.render)
    elif args.mode == "random":
        evaluate_checkpoint(episodes_override=args.episodes, random_policy=True, render=args.render)
    elif args.mode == "plot":
        plot_training(output_path=args.output, plot_name=args.plot_name)


if __name__ == "__main__":
    main()
