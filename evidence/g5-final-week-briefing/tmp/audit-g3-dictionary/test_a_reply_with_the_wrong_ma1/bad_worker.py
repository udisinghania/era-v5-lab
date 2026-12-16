import sys
for line in sys.stdin.buffer:
    if not line.strip():
        break
sys.stdout.buffer.write(b'1KTS\x02\x00\x00\x00')
sys.stdout.buffer.flush()
sys.exit(0)
