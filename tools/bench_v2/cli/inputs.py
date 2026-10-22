"""Reusable terminal inputs, independent of benchmark settings."""


def prompt(label, default, convert=str):
    """Ask until a value is valid; Enter accepts the displayed default."""
    while True:
        try:
            answer = input(f"{label} [{default}]: ").strip()
            return convert(answer if answer else str(default))
        except ValueError as exc:
            print(f"Invalid value: {exc}")
        except EOFError:
            raise ValueError(
                "Interactive input ended. Use --non-interactive --config run.yaml "
                "for unattended runs."
            ) from None


def select(label, default, values):
    """Prompt for one of the supplied values."""

    def convert(value):
        if value not in values:
            raise ValueError(f"choose from {', '.join(values)}")
        return value

    return prompt(label, default, convert)
