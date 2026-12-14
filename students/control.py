"""Apply the model's decision to both wheels and compare two inference paths."""
import argparse
from experiment import compare, http_prediction


def wheel_targets(blocked):
    # TODO: Return zero wheel speeds when a blocked frame is accepted.
    return (5.7, 5.7)  # rad/s, approximately 0.5 m/s with these wheels


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay-ms", type=float, default=100)
    parser.add_argument("--http", action="store_true", help="use the running local API server")
    args = parser.parse_args()
    compare(wheel_targets, args.delay_ms, http_prediction if args.http else None)
