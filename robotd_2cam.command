#!/usr/bin/env bash
# robotd с камерой гриппера и камерой MacBook: так нужно для текстовых команд
cd "$(dirname "$0")"
exec .venv/bin/python robotd.py --cameras USB,FaceTime
