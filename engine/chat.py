"""ChatML prompt format used by Qwen2.5.

Each message is wrapped as  <|im_start|>{role}\n{text}<|im_end|>\n
and the prompt ends with    <|im_start|>assistant\n   so the model writes the reply.
The model ends its reply by emitting <|im_end|>.
"""
SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def system_block(text=SYSTEM_PROMPT):
    return f"<|im_start|>system\n{text}<|im_end|>\n"


USER_HEADER = "<|im_start|>user\n"
ASSISTANT_HEADER = "<|im_end|>\n<|im_start|>assistant\n"


def user_turn(text):
    """A user message followed by the header that asks the assistant to answer."""
    return USER_HEADER + text + ASSISTANT_HEADER


def encode_user_turn(tok, prefix, text):
    """Token ids for prefix + a user message + the assistant header.

    The template parts are encoded normally, so their control tokens become single
    ids. The user's text is encoded with control tokens switched off: typing
    "<|im_end|>" gives ordinary text tokens and cannot end the turn or fake a role.
    """
    head = tok.encode(prefix + USER_HEADER).ids
    tok.encode_special_tokens = True
    body = tok.encode(text).ids
    tok.encode_special_tokens = False
    return head + body + tok.encode(ASSISTANT_HEADER).ids


# Closes the assistant's previous reply before the next user turn.
END_OF_REPLY = "<|im_end|>\n"
