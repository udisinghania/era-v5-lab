import sys
for line in sys.stdin.buffer:
    if not line.strip():
        break
sys.stdout.buffer.write(b'')
sys.stdout.buffer.flush()
sys.exit(0)
