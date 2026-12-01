from .processing import process_video


def main() -> None:
    from .cli import main as run_model

    run_model()


__all__ = ["process_video", "main"]
