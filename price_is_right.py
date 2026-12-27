import html
import queue
import re
import sys
import threading

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from deal_agent_framework import DealAgentFramework

REFRESH_SECONDS = 300  # scan for new deals every 5 minutes
ANSI = re.compile(r"\x1b\[[0-9;]*m")
LOG_COLORS = {
    "[Planning Agent]": "#00dddd",
    "[Scanner Agent]": "#00ffff",
    "[Specialist Agent]": "#ff7800",
    "[Frontier Agent]": "#ffaa00",
    "[Ensemble Agent]": "#ff00ff",
    "[Messaging Agent]": "#00ff00",
    "[Agent Framework]": "#0078ff",
}


class Tee:
    """Mirror everything written to stdout into a queue so the UI can show the agent logs live"""

    def __init__(self, original, q: queue.Queue):
        self.original, self.q, self.buffer = original, q, ""

    def write(self, text):
        self.original.write(text)
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            line = ANSI.sub("", line).strip()
            if line and "HTTP Request" not in line:
                self.q.put(line)
        return len(text)

    def flush(self):
        self.original.flush()

    def __getattr__(self, name):
        return getattr(self.original, name)


log_queue: queue.Queue = queue.Queue()
sys.stdout = Tee(sys.stdout, log_queue)

framework = DealAgentFramework()
run_lock = threading.Lock()


def colorize(line: str) -> str:
    color = next((c for tag, c in LOG_COLORS.items() if tag in line), "#dddddd")
    return f'<span style="color:{color}">{html.escape(line)}</span>'


def render_logs(lines) -> str:
    body = "<br>".join(colorize(line) for line in lines[-18:])
    return (
        '<div style="height:420px;overflow-y:auto;background:#111;padding:10px;'
        f'font-family:monospace;font-size:12px;border-radius:6px">{body}</div>'
    )


HEADERS = ["Deal Description", "Price", "Estimate", "Discount", "URL"]


def table_rows():
    rows = [
        [
            opp.deal.product_description,
            round(opp.deal.price, 2),
            round(opp.estimate, 2),
            round(opp.discount, 2),
            opp.deal.url,
        ]
        for opp in framework.memory
    ]
    return pd.DataFrame(rows, columns=HEADERS)


def make_plot():
    documents, reduced, colors, hover = framework.get_plot_data()
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=reduced[:, 0],
                y=reduced[:, 1],
                z=reduced[:, 2],
                mode="markers",
                marker=dict(size=3, color=colors, opacity=0.7),
                text=hover,
                hoverinfo="text",
            )
        ]
    )
    fig.update_layout(
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="manual", aspectratio=dict(x=2.2, y=2.2, z=1)),
        height=420,
        margin=dict(r=5, b=1, l=5, t=2),
    )
    return fig


def run_framework():
    """Run the planner once. Skipped if a run is already in progress."""
    if not run_lock.acquire(blocking=False):
        return
    try:
        framework.run()
    except Exception as e:  # keep the UI alive; the error shows in the logs
        log_queue.put(f"[Agent Framework] Run failed: {type(e).__name__}: {e}")
    finally:
        run_lock.release()


def start_run_thread():
    if not run_lock.locked():
        threading.Thread(target=run_framework, daemon=True).start()


def stream(state):
    """Generator that keeps the logs panel and table up to date while the page is open"""
    lines = state or []
    while True:
        try:
            lines.append(log_queue.get(timeout=1))
        except queue.Empty:
            pass
        else:
            while not log_queue.empty():
                lines.append(log_queue.get_nowait())
        yield lines, render_logs(lines), table_rows()


def on_row_select(evt: gr.SelectData):
    """Clicking a row re-sends the push notification for that opportunity"""
    row = evt.index[0]
    if 0 <= row < len(framework.memory):
        framework.init_agents_as_needed()
        framework.planner.messenger.alert(framework.memory[row])


def build_ui():
    with gr.Blocks(title="The Price is Right", fill_width=True) as ui:
        state = gr.State([])
        with gr.Row():
            gr.Markdown(
                '<div style="text-align:center;font-size:24px"><strong>The Price is Right</strong> '
                "- Autonomous Agent Framework that hunts for deals</div>"
            )
        with gr.Row():
            gr.Markdown(
                '<div style="text-align:center;font-size:14px">A collaboration of agents: a fine-tuned Specialist model on Modal, '
                "RAG-backed frontier LLMs, an ensemble, a scanner, a messenger, and a planner that coordinates them. "
                "Click a row in the table to re-send its push notification.</div>"
            )
        with gr.Row():
            run_button = gr.Button("Scan for deals now", variant="primary")
        with gr.Row():
            opportunities_table = gr.Dataframe(
                value=table_rows(),
                headers=HEADERS,
                datatype=["str", "number", "number", "number", "str"],
                wrap=True,
                column_widths=["45%", "10%", "10%", "10%", "25%"],
                max_height=300,
                interactive=False,
            )
        with gr.Row():
            with gr.Column(scale=1):
                logs = gr.HTML(render_logs([]))
            with gr.Column(scale=1):
                plot = gr.Plot(value=make_plot, show_label=False)

        run_button.click(start_run_thread)
        ui.load(start_run_thread)  # first scan when the page opens
        ui.load(stream, inputs=[state], outputs=[state, logs, opportunities_table], show_progress="hidden")
        gr.Timer(REFRESH_SECONDS).tick(start_run_thread)
        opportunities_table.select(on_row_select)
    return ui


if __name__ == "__main__":
    build_ui().queue().launch(inbrowser=True)
