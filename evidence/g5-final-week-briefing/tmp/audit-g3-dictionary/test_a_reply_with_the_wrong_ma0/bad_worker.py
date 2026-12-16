import sys
for line in sys.stdin.buffer:
    if not line.strip():
        break
sys.stdout.buffer.write(b'xV4\x12\x01\x00\x00\x00')
sys.stdout.buffer.flush()
sys.exit(0)
