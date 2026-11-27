#include "model.h"
#include "vocab.h"
#include "generate.h"

#include <stdlib.h>

int main(void)
{
    Model *model = NULL;
    corpus corpus;

    /*
    corpus_load("data/tinyshakespeare.txt", &corpus);
    corpus_build_vocab(&corpus);

    model = model_create(corpus.vocab_size, 8, 128);
    model_train_steps(model, &corpus, 500000, 0.01f, 10000);

    int saved = model_save(model, &corpus, "models/tinyshakespeare.bin");
    printf("saved: %d\n", saved);
    */

    model_load("models/tinyshakespeare.bin", &model, &corpus);
    if (model == NULL)
    {
        return EXIT_FAILURE;
    }

    generate(model, &corpus, "tit for ", 200, 1.0f, false);
    model_free(model);

    return EXIT_SUCCESS;
}
