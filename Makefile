CC = gcc
CFLAGS = -Wall -Wextra -O2
SRC = src

ifeq ($(OS),Windows_NT)
EXE = .exe
else
EXE =
endif

MATRIX = test_matrix$(EXE)
ACTIVATIONS = test_activations$(EXE)
VOCAB = test_vocab$(EXE)
MODEL = test_model$(EXE)
ATTENTION = test_attention$(EXE)
MAIN = shakespeare$(EXE)
TOY_TEST = toy_test$(EXE)

.PHONY: test run toy clean

test: $(MATRIX) $(ACTIVATIONS) $(VOCAB) $(MODEL) $(ATTENTION)
	./$(MATRIX)
	./$(ACTIVATIONS)
	./$(VOCAB)
	./$(MODEL)
	./$(ATTENTION)

$(ATTENTION): $(SRC)/test_attention.c $(SRC)/attention.c $(SRC)/attention.h $(SRC)/activations.c $(SRC)/activations.h $(SRC)/matrices.c $(SRC)/matrices.h
	$(CC) $(CFLAGS) -o $(ATTENTION) $(SRC)/test_attention.c $(SRC)/attention.c $(SRC)/activations.c $(SRC)/matrices.c -lm

run: $(MAIN)
	./$(MAIN) $(ARGS)

toy: $(TOY_TEST)
	./$(TOY_TEST) $(ARGS)

clean:
	$(RM) $(MATRIX) $(ACTIVATIONS) $(VOCAB) $(MODEL) $(ATTENTION) $(MAIN) $(TOY_TEST)

$(TOY_TEST): $(SRC)/toy_test.c $(SRC)/model.c $(SRC)/model.h $(SRC)/attention.c $(SRC)/attention.h $(SRC)/activations.c $(SRC)/activations.h $(SRC)/vocab.c $(SRC)/vocab.h $(SRC)/matrices.c $(SRC)/matrices.h $(SRC)/generate.c $(SRC)/generate.h
	$(CC) $(CFLAGS) -o $(TOY_TEST) $(SRC)/toy_test.c $(SRC)/model.c $(SRC)/attention.c $(SRC)/activations.c $(SRC)/vocab.c $(SRC)/matrices.c $(SRC)/generate.c -lm

$(MAIN): $(SRC)/main.c $(SRC)/model.c $(SRC)/model.h $(SRC)/attention.c $(SRC)/attention.h $(SRC)/activations.c $(SRC)/activations.h $(SRC)/vocab.c $(SRC)/vocab.h $(SRC)/matrices.c $(SRC)/matrices.h $(SRC)/generate.c $(SRC)/generate.h
	$(CC) $(CFLAGS) -o $(MAIN) $(SRC)/main.c $(SRC)/model.c $(SRC)/attention.c $(SRC)/activations.c $(SRC)/vocab.c $(SRC)/matrices.c $(SRC)/generate.c -lm

$(MATRIX): $(SRC)/test_matrix.c $(SRC)/matrices.c $(SRC)/matrices.h
	$(CC) $(CFLAGS) -o $(MATRIX) $(SRC)/test_matrix.c $(SRC)/matrices.c

$(ACTIVATIONS): $(SRC)/test_activations.c $(SRC)/activations.c $(SRC)/activations.h $(SRC)/matrices.c $(SRC)/matrices.h
	$(CC) $(CFLAGS) -o $(ACTIVATIONS) $(SRC)/test_activations.c $(SRC)/activations.c $(SRC)/matrices.c -lm

$(VOCAB): $(SRC)/test_vocab.c $(SRC)/vocab.c $(SRC)/vocab.h $(SRC)/matrices.c $(SRC)/matrices.h
	$(CC) $(CFLAGS) -o $(VOCAB) $(SRC)/test_vocab.c $(SRC)/vocab.c $(SRC)/matrices.c

$(MODEL): $(SRC)/test_model.c $(SRC)/model.c $(SRC)/model.h $(SRC)/attention.c $(SRC)/attention.h $(SRC)/activations.c $(SRC)/activations.h $(SRC)/vocab.c $(SRC)/vocab.h $(SRC)/matrices.c $(SRC)/matrices.h $(SRC)/generate.c $(SRC)/generate.h
	$(CC) $(CFLAGS) -o $(MODEL) $(SRC)/test_model.c $(SRC)/model.c $(SRC)/attention.c $(SRC)/activations.c $(SRC)/vocab.c $(SRC)/matrices.c $(SRC)/generate.c -lm
