/*
 * Tests for the corpus functions in vocab.c.
 *
 * Build and run (from the project root):
 *   make tests/test_vocab
 *   ./tests/test_vocab
 *
 * Tiny Shakespeare: vocab_size is around 65.
 */

#include "vocab.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_passed = 0;
static int g_failed = 0;

static void check(int condition, const char *name)
{
    if (condition)
    {
        g_passed++;
        printf("PASS %s\n", name);
    }
    else
    {
        g_failed++;
        fprintf(stderr, "FAIL %s\n", name);
    }
}

static void corpus_from_bytes(corpus *c, const char *bytes, size_t length)
{
    memset(c, 0, sizeof *c);
    c->text = (char *)bytes;
    c->length = length;
}

static int chars_are_sorted_unique(const corpus *c)
{
    if (c->vocab_size < 0 || c->vocab_size > 256)
    {
        return 0;
    }
    for (int i = 1; i < c->vocab_size; i++)
    {
        if (c->chars[i] <= c->chars[i - 1])
        {
            return 0;
        }
    }
    return 1;
}

static int stoi_matches_chars(const corpus *c)
{
    for (int b = 0; b < 256; b++)
    {
        int id = c->stoi[b];
        if (id == -1)
        {
            continue;
        }
        if (id < 0 || id >= c->vocab_size || c->chars[id] != (unsigned char)b)
        {
            return 0;
        }
    }
    for (int i = 0; i < c->vocab_size; i++)
    {
        if (c->stoi[c->chars[i]] != i)
        {
            return 0;
        }
    }
    return 1;
}

static void test_build_sorted_vocab(void)
{
    corpus c;
    /* Appearance order is c, b, a, newline. Sorted order is the opposite. */
    const char text[] = "cba\nc";
    corpus_from_bytes(&c, text, 5);
    corpus_build_vocab(&c);

    check(c.vocab_size == 4, "unique bytes collapse to vocab_size 4");
    check(chars_are_sorted_unique(&c), "chars are strictly increasing");
    check(c.chars[0] == '\n', "newline is the smallest present byte");
    check(c.chars[1] == 'a' && c.chars[2] == 'b' && c.chars[3] == 'c',
          "letters follow byte order, not appearance order");
    check(stoi_matches_chars(&c), "stoi is the inverse of chars");
    check(c.stoi[(unsigned char)'z'] == -1, "absent letter is -1");
    check(vocab_encode_char(&c, 'z') == -1, "encoding an absent letter is -1");
    check(vocab_encode_char(&c, 'z') != 0, "an absent letter is not index 0");
}

static void test_roundtrip_known_phrase(void)
{
    corpus c;
    const char text[] = "First Citizen:\nBefore we proceed.";
    const char phrase[] = "First Citizen:";
    corpus_from_bytes(&c, text, sizeof text - 1);
    corpus_build_vocab(&c);

    char decoded[sizeof phrase];
    int ok = 1;
    for (size_t i = 0; phrase[i] != '\0'; i++)
    {
        int id = vocab_encode_char(&c, phrase[i]);
        if (id < 0 || (unsigned char)vocab_decode_char(&c, id) != (unsigned char)phrase[i])
        {
            ok = 0;
        }
        decoded[i] = (char)vocab_decode_char(&c, id);
    }
    decoded[sizeof phrase - 1] = '\0';
    check(ok, "each character of \"First Citizen:\" roundtrips");
    check(strcmp(decoded, phrase) == 0, "decoded phrase is \"First Citizen:\"");
    check(vocab_encode_char(&c, 'F') != (unsigned char)'F',
          "token id is the vocab index, not raw ASCII");
}

static void test_high_byte(void)
{
    corpus c;
    char text[4];
    text[0] = 'a';
    text[1] = (char)0xC1;
    text[2] = 'b';
    text[3] = (char)0xC1;
    corpus_from_bytes(&c, text, 4);
    corpus_build_vocab(&c);

    int id = vocab_encode_char(&c, (char)0xC1);
    check(c.vocab_size == 3, "a high byte counts once");
    check(id == 2, "byte 0xC1 sorts after 'a' and 'b'");
    check(vocab_decode_char(&c, id) == 0xC1, "decoding the high byte returns 0xC1");
    check(vocab_encode_char(&c, (char)0x01) == -1, "a different high-range miss stays -1");
}

static void test_empty_text(void)
{
    corpus c;
    corpus_from_bytes(&c, "", 0);
    corpus_build_vocab(&c);

    check(c.vocab_size == 0, "empty text has an empty vocabulary");
    int all_missing = 1;
    for (int b = 0; b < 256; b++)
    {
        if (c.stoi[b] != -1)
        {
            all_missing = 0;
        }
    }
    check(all_missing, "empty text leaves every stoi entry at -1");
}

static int write_bytes(const char *path, const void *bytes, size_t length)
{
    FILE *fp = fopen(path, "wb");
    if (fp == NULL)
    {
        return 0;
    }
    size_t written = fwrite(bytes, 1, length, fp);
    fclose(fp);
    return written == length;
}

static void test_corpus_load(void)
{
    const char path[] = "test_vocab_sample.txt";
    const char bytes[] = "ab\n";
    check(write_bytes(path, bytes, 3), "sample file is written");

    corpus c;
    memset(&c, 0, sizeof c);
    corpus_load((char *)path, &c);

    check(c.text != NULL, "corpus_load returns the file bytes");
    check(c.length == 3, "length counts the bytes and not the terminator");
    check(c.text != NULL && memcmp(c.text, bytes, 3) == 0, "loaded bytes match the file");
    check(c.text != NULL && c.text[c.length] == '\0', "loaded text is terminated");

    free(c.text);
    remove(path);
}

static const char *shakespeare_path(void)
{
    static const char *candidates[] = {
        "data/tinyshakespeare.txt",
        "../data/tinyshakespeare.txt",
    };
    for (size_t i = 0; i < sizeof candidates / sizeof candidates[0]; i++)
    {
        FILE *fp = fopen(candidates[i], "rb");
        if (fp != NULL)
        {
            fclose(fp);
            return candidates[i];
        }
    }
    return NULL;
}

static void print_vocab(const corpus *c)
{
    printf("vocab \"");
    for (int i = 0; i < c->vocab_size; i++)
    {
        unsigned char ch = c->chars[i];
        if (ch == '\n')
        {
            printf("\\n");
        }
        else if (ch == '\r')
        {
            printf("\\r");
        }
        else if (ch == '\t')
        {
            printf("\\t");
        }
        else if (ch == '\\' || ch == '"')
        {
            printf("\\%c", ch);
        }
        else if (ch < 32 || ch > 126)
        {
            printf("\\x%02x", ch);
        }
        else
        {
            printf("%c", ch);
        }
    }
    printf("\"\n");
    printf("vocab_size %d\n", c->vocab_size);
}

static void test_shakespeare(void)
{
    const char *path = shakespeare_path();
    check(path != NULL, "tinyshakespeare.txt is reachable");
    if (path == NULL)
    {
        return;
    }

    corpus c;
    memset(&c, 0, sizeof c);
    corpus_load((char *)path, &c);
    check(c.text != NULL && c.length > 1000, "shakespeare text is loaded");
    if (c.text == NULL)
    {
        return;
    }

    CorpusSplit split;
    int split_ok = corpus_split_paragraphs(c.text, c.length, &split);
    check(split_ok, "tiny Shakespeare splits into train, validation and test");
    if (split_ok)
    {
        check(split.train.start == 0 &&
              split.validation.start == split.train.length &&
              split.test.start == split.train.length + split.validation.length &&
              split.test.start + split.test.length == c.length,
              "Shakespeare split covers contiguous byte ranges");
        check(split.train.length * 100 >= c.length * 85 &&
              split.train.length * 100 <= c.length * 95 &&
              split.validation.length * 100 >= c.length * 2 &&
              split.validation.length * 100 <= c.length * 8 &&
              split.test.length * 100 >= c.length * 2,
              "Shakespeare split stays close to 90/5/5");
    }

    corpus_build_vocab(&c);
    print_vocab(&c);

    check(c.vocab_size > 50 && c.vocab_size < 80, "shakespeare vocab_size is near 65");
    check(chars_are_sorted_unique(&c), "shakespeare chars are sorted");
    check(stoi_matches_chars(&c), "shakespeare stoi matches chars");
    check(vocab_encode_char(&c, '\x01') == -1, "a byte absent from shakespeare is -1");

    const char phrase[] = "First Citizen:";
    int roundtrip = 1;
    for (size_t i = 0; phrase[i] != '\0'; i++)
    {
        int id = vocab_encode_char(&c, phrase[i]);
        if (id < 0 || vocab_decode_char(&c, id) != (unsigned char)phrase[i])
        {
            roundtrip = 0;
        }
    }
    check(roundtrip, "shakespeare decodes the encoding of \"First Citizen:\"");

    free(c.text);
}

static void print_one_hot(const matrix *out)
{
    printf("[");
    for (int col = 0; col < out->cols; col++)
    {
        if (col > 0)
        {
            printf(", ");
        }
        printf("%.0f", matrix_get((matrix *)out, 0, col, false));
    }
    printf("]\n");
}

static void print_ids(const int *ids, int count, int target)
{
    printf("ids [");
    for (int i = 0; i < count; i++)
    {
        if (i > 0)
        {
            printf(", ");
        }
        printf("%d", ids[i]);
    }
    printf("] target %d\n", target);
}

static int one_hot_matches(const matrix *out, const float *expected)
{
    for (int col = 0; col < out->cols; col++)
    {
        if (matrix_get((matrix *)out, 0, col, false) != expected[col])
        {
            return 0;
        }
    }
    return 1;
}

static void test_sample_and_one_hot(void)
{
    corpus c;
    const char text[] = "abca";
    corpus_from_bytes(&c, text, 4);
    corpus_build_vocab(&c);

    int context = 2;
    int input_ids[8];
    int target = -1;
    matrix *out = matrix_create(1, context * c.vocab_size);

    printf("\nfixed windows on \"abca\"\n");

    input_ids[0] = vocab_encode_char(&c, 'a');
    input_ids[1] = vocab_encode_char(&c, 'b');
    vocab_window_to_one_hot(&c, input_ids, context, out);
    printf("window \"ab\" ");
    print_ids(input_ids, context, vocab_encode_char(&c, 'c'));
    printf("one-hot ");
    print_one_hot(out);
    const float ab_hot[] = {1, 0, 0, 0, 1, 0};
    check(one_hot_matches(out, ab_hot), "window ab is [1, 0, 0, 0, 1, 0]");

    input_ids[0] = vocab_encode_char(&c, 'b');
    input_ids[1] = vocab_encode_char(&c, 'c');
    vocab_window_to_one_hot(&c, input_ids, context, out);
    printf("window \"bc\" ");
    print_ids(input_ids, context, vocab_encode_char(&c, 'a'));
    printf("one-hot ");
    print_one_hot(out);
    const float bc_hot[] = {0, 1, 0, 0, 0, 1};
    check(one_hot_matches(out, bc_hot), "window bc is [0, 1, 0, 0, 0, 1]");

    printf("\ncorpus_sample calls\n");
    srand(1);
    int samples_ok = 1;
    for (int n = 0; n < 4; n++)
    {
        corpus_sample(&c, context, input_ids, &target);
        vocab_window_to_one_hot(&c, input_ids, context, out);

        char window[8];
        window[0] = (char)vocab_decode_char(&c, input_ids[0]);
        window[1] = (char)vocab_decode_char(&c, input_ids[1]);
        window[2] = '\0';
        char next = (char)vocab_decode_char(&c, target);

        printf("sample %d: window \"%s\" target '%c'\n", n, window, next);
        print_ids(input_ids, context, target);
        printf("one-hot ");
        print_one_hot(out);

        char piece[4] = {window[0], window[1], next, '\0'};
        if (strstr(text, piece) == NULL)
        {
            samples_ok = 0;
        }
    }
    check(samples_ok, "each sample is a real window of \"abca\" followed by the next character");

    matrix_free(out);
}

static void test_bpe_roundtrip(void)
{
    corpus c = {0};
    char training[] = "abababa";
    c.text = training;
    c.length = sizeof training - 1;
    int trained = bpe_train(&c);
    check(trained, "BPE trains on abababa");
    if (!trained)
        return;

    const unsigned char bytes[] = {'a', 'b', 'a', 'b', ' ', '\n', 0xc3, 0xa9, 0};
    const int expected_ids[] = {257, ' ', '\n', 0xc3, 0xa9, 0};
    int *ids;
    size_t count;
    int encoded = bpe_encode(&c.bpe, bytes, sizeof bytes, &ids, &count);
    check(encoded && count == sizeof expected_ids / sizeof expected_ids[0] &&
          memcmp(ids, expected_ids, sizeof expected_ids) == 0,
          "BPE encode applies merge rules in training order");

    unsigned char decoded[sizeof bytes];
    size_t length = 0;
    int decoded_all = encoded;
    for (size_t i = 0; i < count; i++)
    {
        size_t written = bpe_decode_token(&c.bpe, ids[i], decoded + length,
                                          sizeof decoded - length);
        if (written == 0)
        {
            decoded_all = 0;
            break;
        }
        length += written;
    }
    check(decoded_all && length == sizeof bytes && memcmp(decoded, bytes, length) == 0,
          "BPE roundtrip preserves spaces, line feeds, UTF-8 and NUL");
    check(bpe_decode_token(&c.bpe, 257, decoded, 3) == 0,
          "BPE decode rejects a buffer smaller than the token");
    check(bpe_decode_token(&c.bpe, 258, decoded, sizeof decoded) == 0,
          "BPE decode rejects an unknown token ID");
    free(ids);
    free(c.token_ids);
}

static void test_token_windows(void)
{
    int tokens[] = {97, 256, 98, 99};
    corpus c = {0};
    c.token_ids = tokens;
    c.token_count = sizeof tokens / sizeof tokens[0];

    int input_ids[3];
    int target;
    check(corpus_token_window_at(&c, 2, 0, input_ids, &target) &&
          input_ids[0] == 97 && input_ids[1] == 256 && target == 98,
          "BPE first window keeps the merged token ID");
    check(corpus_token_window_at(&c, 2, 1, input_ids, &target) &&
          input_ids[0] == 256 && input_ids[1] == 98 && target == 99,
          "BPE last window uses the final token as the target");
    check(!corpus_token_window_at(&c, 2, 2, input_ids, &target),
          "BPE rejects a start without room for a target");
    check(corpus_sample_tokens(&c, 3, input_ids, &target) &&
          input_ids[0] == 97 && input_ids[1] == 256 && input_ids[2] == 98 && target == 99,
          "BPE sampling returns the only available window");
    check(!corpus_sample_tokens(&c, 0, input_ids, &target) &&
          !corpus_sample_tokens(&c, -1, input_ids, &target) &&
          !corpus_sample_tokens(&c, 4, input_ids, &target) &&
          !corpus_sample_tokens(&c, 5, input_ids, &target),
          "BPE sampling rejects invalid context sizes");
    check(!corpus_sample_tokens(&(corpus){0}, 1, input_ids, &target),
          "BPE sampling rejects an empty token sequence");

    int five_tokens[] = {10, 11, 12, 13, 14};
    corpus five = {.token_ids = five_tokens,
                   .token_count = sizeof five_tokens / sizeof five_tokens[0]};
    check(corpus_token_window_count(&five, 2) == 3,
          "five tokens with context two have three valid windows");
    check(corpus_token_window_at(&five, 2, 2, input_ids, &target) &&
          input_ids[0] == 12 && input_ids[1] == 13 && target == 14,
          "the final five-token window predicts the fifth token");
    check(corpus_token_window_count(&five, 5) == 0,
          "a block with no token after the context has no valid windows");

    int shifted_inputs[4];
    int shifted_targets[4];
    check(corpus_token_sequences_at(&five, 4, 0, shifted_inputs, shifted_targets) &&
          shifted_inputs[0] == 10 && shifted_inputs[1] == 11 &&
          shifted_inputs[2] == 12 && shifted_inputs[3] == 13 &&
          shifted_targets[0] == 11 && shifted_targets[1] == 12 &&
          shifted_targets[2] == 13 && shifted_targets[3] == 14,
          "context four produces the expected one-token-shifted sequences");
    check(!corpus_token_sequences_at(&five, 4, 1, shifted_inputs, shifted_targets),
          "shifted sequences cannot extend beyond their block");
    check(corpus_sample_token_sequences(&five, 4, shifted_inputs, shifted_targets) &&
          shifted_inputs[0] == 10 && shifted_inputs[3] == 13 &&
          shifted_targets[0] == 11 && shifted_targets[3] == 14,
          "sampling returns the only available shifted sequence pair");
}

static void test_corpus_paragraph_split(void)
{
    const size_t paragraph_length = 7;
    const size_t paragraph_count = 100;
    const size_t length = paragraph_length * paragraph_count;
    char *text = malloc(length);
    check(text != NULL, "paragraph-split fixture allocates");
    if (text == NULL)
        return;

    for (size_t paragraph = 0; paragraph < paragraph_count; paragraph++)
    {
        size_t start = paragraph * paragraph_length;
        memset(text + start, (int)('A' + paragraph % 26), 5);
        memcpy(text + start + 5, "\n\n", 2);
    }

    CorpusSplit split;
    int ok = corpus_split_paragraphs(text, length, &split);
    check(ok, "large corpus splits at paragraph boundaries");
    if (ok)
    {
        check(split.train.start == 0 &&
              split.train.length + split.validation.length + split.test.length == length &&
              split.validation.start == split.train.length &&
              split.test.start == split.train.length + split.validation.length,
              "split ranges are contiguous and cover the entire input");
        check(split.train.length * 100 >= length * 85 &&
              split.train.length * 100 <= length * 95 &&
              split.validation.length * 100 >= length * 2 &&
              split.validation.length * 100 <= length * 8 &&
              split.test.length * 100 >= length * 2,
              "split sizes stay close to 90/5/5 percentages");
        check(split.train.length % paragraph_length == 0 &&
              split.validation.length % paragraph_length == 0 &&
              split.test.length % paragraph_length == 0,
              "every split boundary follows a complete paragraph");
        check(memcmp(text, text + split.train.start, split.train.length) == 0 &&
              memcmp(text + split.validation.start,
                     text + split.train.length, split.validation.length) == 0 &&
              memcmp(text + split.test.start,
                     text + split.train.length + split.validation.length,
                     split.test.length) == 0,
              "joining the split ranges reproduces the source bytes");
    }
    free(text);

    const char crlf_text[] = "aaa\r\n\r\nbbb\r\n\r\nccc\r\n\r\nddd\r\n\r\neee\r\n\r\n"
                             "fff\r\n\r\nggg\r\n\r\nhhh\r\n\r\niii\r\n\r\njjj\r\n\r\n"
                             "kkk\r\n\r\nlll\r\n\r\nmmm\r\n\r\nnnn\r\n\r\nooo\r\n\r\n"
                             "ppp\r\n\r\nqqq\r\n\r\nrrr\r\n\r\nsss\r\n\r\nttt\r\n\r\n"
                             "uuu\r\n\r\nvvv\r\n\r\nwww\r\n\r\nxxx\r\n\r\nyyy\r\n\r\n"
                             "zzz\r\n\r\naaa\r\n\r\nbbb\r\n\r\nccc\r\n\r\nddd\r\n\r\n"
                             "eee\r\n\r\nfff\r\n\r\nggg\r\n\r\nhhh\r\n\r\niii\r\n\r\n"
                             "jjj\r\n\r\nkkk\r\n\r\nlll\r\n\r\nmmm\r\n\r\nnnn\r\n\r\n"
                             "ooo\r\n\r\nppp\r\n\r\nqqq\r\n\r\nrrr\r\n\r\nsss\r\n\r\n"
                             "ttt\r\n\r\nuuu\r\n\r\nvvv\r\n\r\nwww\r\n\r\nxxx\r\n\r\nyyy\r\n\r\n"
                             "zzz\r\n\r\naaa\r\n\r\nbbb\r\n\r\nccc\r\n\r\nddd\r\n\r\neee\r\n\r\n"
                             "fff\r\n\r\nggg\r\n\r\nhhh\r\n\r\niii\r\n\r\njjj\r\n\r\n"
                             "kkk\r\n\r\nlll\r\n\r\nmmm\r\n\r\nnnn\r\n\r\nooo\r\n\r\n"
                             "ppp\r\n\r\nqqq\r\n\r\nrrr\r\n\r\nsss\r\n\r\nttt\r\n\r\n"
                             "uuu\r\n\r\nvvv\r\n\r\nwww\r\n\r\nxxx\r\n\r\nyyy\r\n\r\n"
                             "zzz\r\n\r\naaa\r\n\r\nbbb\r\n\r\nccc\r\n\r\nddd\r\n\r\neee\r\n\r\n"
                             "fff\r\n\r\nggg\r\n\r\nhhh\r\n\r\niii\r\n\r\njjj\r\n\r\n"
                             "kkk\r\n\r\nlll\r\n\r\nmmm\r\n\r\nnnn\r\n\r\nooo\r\n\r\n"
                             "ppp\r\n\r\nqqq\r\n\r\nrrr\r\n\r\nsss\r\n\r\nttt\r\n\r\n";
    check(corpus_split_paragraphs(crlf_text, sizeof crlf_text - 1, &split),
          "CRLF paragraph separators are supported");
    check(!corpus_split_paragraphs("short text", 10, &split),
          "unsplittable text returns failure");
    check(!corpus_split_paragraphs(NULL, length, &split),
          "null input returns failure");
    check(!corpus_split_paragraphs("long enough text", 16, NULL),
          "null output returns failure");
}

static void test_bpe_uses_training_range_only(void)
{
    const size_t paragraph_length = 7;
    const size_t paragraph_count = 100;
    const size_t length = paragraph_length * paragraph_count;
    char *text = malloc(length);
    check(text != NULL, "BPE split fixture allocates");
    if (text == NULL)
        return;

    for (size_t paragraph = 0; paragraph < paragraph_count; paragraph++)
    {
        size_t start = paragraph * paragraph_length;
        int byte = paragraph >= 92 ? 'x' : 'a';
        memset(text + start, byte, 5);
        memcpy(text + start + 5, "\n\n", 2);
    }

    CorpusSplit split;
    int ok = corpus_split_paragraphs(text, length, &split);
    corpus train = {0};
    corpus validation = {0};
    if (ok)
    {
        train.text = text + split.train.start;
        train.length = split.train.length;
        validation.text = text + split.validation.start;
        validation.length = split.validation.length;
        ok = bpe_train(&train) &&
             bpe_encode(&train.bpe, (const unsigned char *)validation.text,
                        validation.length, &validation.token_ids,
                        &validation.token_count);
    }
    check(ok, "BPE trains on the training range and encodes validation");
    if (ok)
    {
        int validation_pair_is_unmerged = 1;
        for (int i = 0; i < train.bpe.merge_count; i++)
        {
            if (train.bpe.merges[i].left == 'x' &&
                train.bpe.merges[i].right == 'x')
                validation_pair_is_unmerged = 0;
        }
        int validation_pair_remains = 0;
        for (size_t i = 1; i < validation.token_count; i++)
        {
            if (validation.token_ids[i - 1] == 'x' &&
                validation.token_ids[i] == 'x')
                validation_pair_remains = 1;
        }
        check(validation_pair_is_unmerged && validation_pair_remains,
              "a pair exclusive to validation is not learned by BPE");
    }
    free(validation.token_ids);
    free(train.token_ids);
    free(text);
}

int main(void)
{
    test_build_sorted_vocab();
    test_roundtrip_known_phrase();
    test_high_byte();
    test_empty_text();
    test_corpus_load();
    test_shakespeare();
    test_sample_and_one_hot();
    test_bpe_roundtrip();
    test_token_windows();
    test_corpus_paragraph_split();
    test_bpe_uses_training_range_only();

    printf("%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
