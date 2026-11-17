"""Talk to the agent live over WebRTC (Pipecat's prebuilt browser client).

    uv run python -m sva.bot -t webrtc            # then open http://localhost:7860/client

The browser does echo cancellation and noise suppression (getUserMedia
defaults), which the report requires to run on the device; the server never
sees speaker bleed. The runner binds to localhost.
"""

from __future__ import annotations

import sva  # noqa: F401  (DLL fix)

from loguru import logger
from pipecat.runner.types import RunnerArguments, SmallWebRTCRunnerArguments
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.workers.runner import WorkerRunner

from sva.config import load_profile
from sva.pipeline import IN_RATE, OUT_RATE, build_task


async def bot(runner_args: RunnerArguments):
    if not isinstance(runner_args, SmallWebRTCRunnerArguments):
        raise RuntimeError("run with -t webrtc")
    profile = load_profile()
    logger.info(f"profile {profile.to_dict()}")
    transport = SmallWebRTCTransport(
        webrtc_connection=runner_args.webrtc_connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_in_sample_rate=IN_RATE,
            audio_out_enabled=True,
            audio_out_sample_rate=OUT_RATE,
        ),
    )
    task, _ = build_task(transport, profile)

    @transport.event_handler("on_client_disconnected")
    async def _gone(_transport, _client):
        await task.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(task)
    await runner.run()


if __name__ == "__main__":
    import sys

    # The runner prints a box-drawing banner; a cp1252 Windows console can't encode it.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    from pipecat.runner.run import main

    main()
