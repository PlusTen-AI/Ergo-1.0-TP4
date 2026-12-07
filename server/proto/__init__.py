"""The chat protocol. chat_template.jinja is the checkpoint's chat template (unchanged but for one leading comment line
naming its license; LICENSE.Amazon-Ergo beside it, NOTICE lists it): the format's source. The server does not run it:
Ergo's prompt is encoded straight to token ids as the model maker's serving code does (server/chat_model.py Chat,
vLLM's encode_ergo_messages), which gives the same ids as this template under Hugging Face for any conversation whose
client text spells no control token (engine/tests/chat_check.py renders both). Common: render.py, tokens.py (the
Jinja path of other models, unused here), stream.py (the detokeniser, tool-call events)."""
