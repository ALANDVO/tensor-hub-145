# Tensor Hub - AI Engineering Platform — Alan Vo

Current version: `1.4.0`.

> Work in progress. This checkpoint may be incomplete or fail tests. See PLAN.md and STATUS.md before use.


Tensor Hub is a platform for learning AI engineering concepts and building practical AI applications. This repository contains educational materials for understanding and implementing various AI and machine learning concepts.

## Overview

This repository follows an incremental development approach, where each phase builds upon the previous ones to create a comprehensive understanding of AI engineering. The materials cover a wide range of topics from basic machine learning fundamentals to advanced AI systems.

## Current Status

The latest completed work includes:
- Bug Fix #434: Fixed ArgumentError in build_metrics during threshold tuning for logistic regression (Julia, unverified — no Julia runtime here)
- Demo repair: `demo_logreg.py` no longer crashes at startup, and `demo_logreg_test.py` now runs behavioral tests (5/5 passing)

Run the demo and its tests with:

```
python3 demo_logreg.py
python3 demo_logreg_test.py
```

## Project Structure

- `phases/`: Educational content organized by learning phases
- `test_build_metrics_fix.jl`: Test demonstrating the fix for issue #434 (requires Julia)
- `demo_logreg.py` / `demo_logreg_test.py`: Python logistic regression demo and its tests
- `PLAN.md`: Project roadmap and current progress
- `STATUS.md`: Current project status and completed work
- `verify_fix.md`: Detailed verification of the bug fix

## Educational Content

The `phases/` directory contains educational materials organized into:
- ML Fundamentals (Phase 2): Includes logistic regression implementation
- Multimodal AI (Phase 12): Visual understanding and generation
- Tools and Protocols (Phase 13): Development tools and standards
- Agent Engineering (Phase 14): Building intelligent agents
- Multi-Agent Systems (Phase 16): Coordinated AI systems
- And more phases covering various AI engineering topics

## Contributing

This project follows an incremental development approach. Each phase builds upon previous concepts, allowing for gradual learning and implementation.

## License

MIT License

## Contact

Alan Vo
alanvo@gmail.com
https://alanvo.net
https://x.com/alanvoasi
