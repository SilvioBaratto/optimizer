"""A hand-written ``docker compose --progress plain build`` transcript for the tests.

It follows what BuildKit printed for this stack's two images in CI: every vertex
name carries the service as a prefix, a step index is padded to the width of the
stage's count (``[fund builder  3/10]``), a vertex both images share is announced
once per image under the same ``#N`` and can carry one image's stage name with the
other's step count (``#7``), the two builds interleave, a vertex's header is printed
again when its output resumes, and the failing step ends the transcript with
BuildKit's error summary.
"""

from __future__ import annotations

SAMPLE = """\
#0 building with "desktop-linux" instance using docker driver

#1 [internal] load local bake definitions
#1 reading from stdin 1.07kB done
#1 DONE 0.0s

#2 [fund internal] load build definition from Dockerfile
#2 transferring dockerfile: 3.40kB done
#2 DONE 0.0s

#3 [scheduler internal] load build definition from Dockerfile
#3 DONE 0.0s

#4 [fund internal] load metadata for docker.io/library/python:3.12-slim
#4 DONE 0.9s

#5 [scheduler builder  1/10] FROM docker.io/library/python:3.12-slim@sha256:5b5fe805d367
#5 resolve docker.io/library/python:3.12-slim@sha256:5b5fe805d367 done
#6 [scheduler internal] load build context
#6 transferring context: 412.31kB 0.1s done
#6 DONE 0.1s
#5 [fund builder  1/10] FROM docker.io/library/python:3.12-slim@sha256:5b5fe805d367
#5 DONE 0.2s

#7 [scheduler builder  2/10] COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /usr/local/bin/uv
#7 CACHED

#8 [scheduler builder 3/4] RUN --mount=type=cache,target=/root/.cache/uv     uv sync --frozen --no-dev --package portopt
#8 0.412 Using CPython 3.12.12 interpreter at: /usr/local/bin/python3
#9 [fund builder  3/10] RUN uv sync --frozen --no-dev --package portopt-fund
#9 0.388 [notice] Resolved 214 packages in 2ms
#8 [scheduler builder 3/4] RUN --mount=type=cache,target=/root/.cache/uv     uv sync --frozen --no-dev --package portopt
#8 3.120 Installed 118 packages in 2.71s
#8 DONE 3.4s

#10 [scheduler builder 4/4] COPY ingestion/app ./app
#10 DONE 0.1s

#11 [fund builder  4/10] COPY fund/src ./src
#11 CACHED

#9 4.977 Installed 214 packages in 4.59s
#9 DONE 5.2s

#12 [fund builder  5/10] RUN python -m compileall -q src
#12 0.511 *** Error compiling 'src/fund/broken.py'...
#12 ERROR: process "/bin/sh -c python -m compileall -q src" did not complete successfully: exit code: 1
------
 > [fund builder  5/10] RUN python -m compileall -q src:
0.511 *** Error compiling 'src/fund/broken.py'...
------
failed to solve: process "/bin/sh -c python -m compileall -q src" did not complete successfully: exit code: 1
"""

LINES = SAMPLE.splitlines(keepends=True)
# The same build up to the failing step: a transcript of a build that succeeds.
SUCCESS_LINES = LINES[
    : LINES.index("#12 [fund builder  5/10] RUN python -m compileall -q src\n")
]

# The step lines a plain-output view prints, one per step as it starts.
STARTED_LABELS = [
    "[scheduler builder 1/10] FROM docker.io/library/python:3.12-slim@sha256:5b5fe805d367",
    "[scheduler builder 2/10] COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /usr/local/bin/uv",
    "[scheduler builder 3/4] RUN --mount=type=cache,target=/root/.cache/uv uv sync "
    "--frozen --no-dev --package portopt",
    "[fund builder 3/10] RUN uv sync --frozen --no-dev --package portopt-fund",
    "[scheduler builder 4/4] COPY ingestion/app ./app",
    "[fund builder 4/10] COPY fund/src ./src",
    "[fund builder 5/10] RUN python -m compileall -q src",
]

# "scheduler builder" ends at 4 steps (its highest-numbered step says 4/4, whatever
# the shared vertices claimed) and "fund builder" at 10.
TOTAL_STEPS = 14
# Six of the seven steps reported DONE or CACHED; the last one failed.
DONE_STEPS = 6
