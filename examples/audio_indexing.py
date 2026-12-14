import argparse

from haystack import Pipeline
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore

from haystack_integrations.components.converters.gnani import (
    GnaniTranscriber,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_file")
    parser.add_argument("--language", default="en-IN")
    parser.add_argument("--model", default="prisma-v3.0")
    args = parser.parse_args()

    document_store = InMemoryDocumentStore()

    pipeline = Pipeline()

    pipeline.add_component(
        "transcriber",
        GnaniTranscriber(
            model=args.model,
            language_code=args.language,
        ),
    )

    pipeline.add_component(
        "writer",
        DocumentWriter(document_store=document_store),
    )

    pipeline.connect(
        "transcriber.transcription",
        "writer.documents",
    )

    result = pipeline.run({"transcriber": {"file_path": args.audio_file}})

    print(result)
    print("Indexed documents:", document_store.count_documents())

    for document in document_store.filter_documents():
        print(document.content)


if __name__ == "__main__":
    main()
