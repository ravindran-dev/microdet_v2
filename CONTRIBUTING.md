# Contributing

    pip install -e ".[dev]"
    ruff check . && pytest -q

Studio frontend changes need `npm test && npm run build` in `studio/frontend`; commit the rebuilt assets.

Add a regression test with every bug fix. Never commit datasets or new weights, and never report a metric or
latency that was not measured (record split, hardware and command). Licence: GPL-3.0-or-later.
