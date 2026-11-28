# Getting started

Each chapter in this part builds the same small example: a collection of three documents, each with a 3-dimensional vector, a title and a payload with its language, searched by similarity, by keywords and by both. Pick the interface you use:

- [Rust](rust.md): muninn as a library inside your program.
- [HTTP server](http.md): `muninn serve` and any HTTP client, here curl.
- [Command line](cli.md): import a file of documents and search it without writing code.
- [Python](python.md): the `muninn_db` package.

Real embeddings have hundreds of dimensions and come from a model (sentence-transformers, OpenAI, Cohere, a CLIP model and so on); the 3-dimensional vectors here just keep the examples readable. muninn does not compute embeddings itself: you store and query the vectors your model produces.
