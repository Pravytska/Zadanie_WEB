import time
import gradio as gr

from rag import answer_question


def generate_response(question):
    """Generate an answer and display retrieved sources."""

    if not question.strip():
        return "Please enter a question.", "", ""

    start_time = time.time()

    try:
        answer, sources = answer_question(question)

        elapsed_time = time.time() - start_time

        sources_text = "\n".join(sources)

        status = (
            f"Response generated in {elapsed_time:.2f} seconds. "
            f"Retrieved records: {len(sources)}"
        )

        return answer, sources_text, status

    except Exception as error:

        return (
            f"Error: {error}",
            "",
            "Response generation failed."
        )


CSS = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}

#main-header {
    background: #FFC72C;
    padding: 28px;
    border-radius: 16px;
    margin-bottom: 12px;
}

#main-header h1,
#main-header p {
    color: #242424 !important;
}

#generate-button {
    background: #DA291C !important;
    color: white !important;
    border: none !important;
}

#knowledge-info {
    padding: 14px;
    border: 1px solid #dddddd;
    border-radius: 12px;
}

#answer-panel {
    min-height: 200px;
    padding: 15px;
    border-radius: 12px;
}

#footer {
    text-align: center;
    font-size: 13px;
    opacity: 0.7;
}
"""


theme = gr.themes.Soft(
    primary_hue="amber",
    secondary_hue="red",
    neutral_hue="slate"
)


# Support both Gradio 5 and Gradio 6.
gradio_major = int(gr.__version__.split(".")[0])

block_options = {}
launch_options = {}

if gradio_major >= 6:
    launch_options = {
        "theme": theme,
        "css": CSS
    }
else:
    block_options = {
        "theme": theme,
        "css": CSS
    }


with gr.Blocks(
    title="McDonald's Knowledge Assistant",
    **block_options
) as demo:

    gr.Markdown(
        """
# McDonald's Knowledge Assistant

Retrieval-Augmented Generation based on
ontology and PDF documents.
        """,
        elem_id="main-header"
    )

    gr.Markdown(
        """
**Knowledge base:** 15 PDF documents
&nbsp; | &nbsp;
75 ontology records
&nbsp; | &nbsp;
2,693 indexed knowledge chunks
        """,
        elem_id="knowledge-info"
    )

    with gr.Row():

        with gr.Column(scale=1):

            question = gr.Textbox(
                label="Your question",
                placeholder="Ask a question about McDonald's...",
                lines=4
            )

            with gr.Row():

                generate_button = gr.Button(
                    "Generate answer",
                    variant="primary",
                    elem_id="generate-button"
                )

                clear_button = gr.Button(
                    "Clear",
                    variant="secondary"
                )

            gr.Examples(
                examples=[
                    [
                        "What types of employees are defined "
                        "in the ontology?"
                    ],
                    [
                        "What is the parent class of "
                        "BeverageMachine?"
                    ],
                    [
                        "What are the three steps of the "
                        "Crew Trainer training method?"
                    ],
                    [
                        "What are the main maintenance tasks "
                        "for a Frymaster fryer?"
                    ],
                    [
                        "What are the main goals of the "
                        "Global Happy Meal program?"
                    ]
                ],
                inputs=question,
                label="Example questions"
            )

        with gr.Column(scale=2):

            gr.Markdown("## Assistant response")

            answer = gr.Markdown(
                "Your answer will appear here.",
                elem_id="answer-panel"
            )

            with gr.Accordion(
                "Retrieved knowledge sources",
                open=True
            ):

                sources = gr.Textbox(
                    label="Sources",
                    lines=8,
                    interactive=False
                )

            status = gr.Markdown("")

    gr.Markdown(
        """
Qwen 2.5 7B · Nomic Embed Text · ChromaDB · RDFLib

Academic project — Knowledge Management
        """,
        elem_id="footer"
    )

    generate_button.click(
        fn=generate_response,
        inputs=question,
        outputs=[answer, sources, status]
    )

    question.submit(
        fn=generate_response,
        inputs=question,
        outputs=[answer, sources, status]
    )

    clear_button.click(
        fn=lambda: (
            "",
            "Your answer will appear here.",
            "",
            ""
        ),
        outputs=[question, answer, sources, status]
    )


if __name__ == "__main__":

    demo.queue()

    demo.launch(
        server_name="127.0.0.1",
        share=False,
        inbrowser=True,
        **launch_options
    )