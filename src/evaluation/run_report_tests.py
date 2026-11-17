"""
Automated Report Test Suite — Diagonal & Axis Starting Poses (ISO 18646-2)
==========================================================================
Executes the 8 symmetric starting poses requested for the technical report:

1. Diagonal Positions (4 poses, symmetric 135° / 225°):
   - ( 2.0,  2.0) | θ₀ = 225° (-135°) -> Frente virada para o centro (0, 0)
   - ( 2.0, -2.0) | θ₀ = 135° (+135°) -> Frente virada para o centro (0, 0)
   - (-2.0, -2.0) | θ₀ = 225° (-135°) -> Costas viradas para o centro (0, 0)
   - (-2.0,  2.0) | θ₀ = 135° (+135°) -> Costas viradas para o centro (0, 0)

2. On-Axis Positions at 90° to the Axis (4 poses):
   - ( 2.0,  0.0) | θ₀ =  90° (+90°)  -> Em cima do eixo +X
   - (-2.0,  0.0) | θ₀ = 270° (-90°)  -> Em cima do eixo -X
   - ( 0.0,  2.0) | θ₀ =   0° (  0°)  -> Em cima do eixo +Y
   - ( 0.0, -2.0) | θ₀ = 180° (180°)  -> Em cima do eixo -Y
"""

from __future__ import annotations

import os
import sys
import argparse

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.evaluation.run_batch_benchmark import (
    run_batch_benchmark,
    DEFAULT_DIST_TOL,
    DEFAULT_ANGLE_TOL,
    DEFAULT_DWELL_TIME,
    DEFAULT_MAX_DURATION,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa a bateria de 8 testes do relatório (4 diagonais simétricas + 4 eixos) com repetições ISO 18646-2."
    )
    parser.add_argument("--weights", type=str, default=None, help="Caminho dos pesos da rede treinada")
    parser.add_argument("--outdir", type=str, default=None, help="Pasta de destino para salvar os dados e gráficos")
    parser.add_argument("--gazebo", action="store_true", help="Executar no simulador Gazebo 3D via ROS 2 (sem fallback silencioso)")
    parser.add_argument("--sim", action="store_true", help="Forçar execução em Simulação Cinemática 20 Hz")
    parser.add_argument("--repeats", type=int, default=3, help="Número de repetições por posição (default: 3)")
    parser.add_argument("--dwell-time", type=float, default=None, help=f"Tempo de imobilidade contínua na vaga (default: {DEFAULT_DWELL_TIME}s)")
    parser.add_argument("--max-time", type=float, default=None, help=f"Tempo máximo por tentativa (default: {DEFAULT_MAX_DURATION}s)")
    parser.add_argument("--dist-tol", type=float, default=None, help=f"Tolerância de distância na vaga (default: {DEFAULT_DIST_TOL}m)")
    parser.add_argument("--angle-tol", type=float, default=None, help=f"Tolerância de orientação na vaga (default: {DEFAULT_ANGLE_TOL}rad)")
    args = parser.parse_args()

    if args.gazebo and args.sim:
        raise ValueError("Não é permitido combinar --gazebo e --sim.")

    use_gazebo = bool(args.gazebo)
    if args.outdir:
        out_dir = args.outdir
    else:
        out_dir = (
            "data/evaluation/relatorio_testes_gazebo"
            if use_gazebo
            else "data/evaluation/relatorio_testes_simulacao"
        )

    run_batch_benchmark(
        weights_path=args.weights,
        output_dir=out_dir,
        use_gazebo=use_gazebo,
        suite="report",
        dist_tol=args.dist_tol,
        angle_tol=args.angle_tol,
        dwell_time=args.dwell_time,
        max_duration=args.max_time,
        repeats=args.repeats,
    )


if __name__ == "__main__":
    main()
