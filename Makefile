CC = gcc
SRC = src
TEST_SRC = tests
CFLAGS = -Wall -Wextra -O2 -I$(SRC)

ifeq ($(OS),Windows_NT)
EXE = .exe
else
EXE =
endif

MATRIX = $(TEST_SRC)/test_matrix$(EXE)
ACTIVATIONS = $(TEST_SRC)/test_activations$(EXE)
VOCAB = $(TEST_SRC)/test_vocab$(EXE)
MODEL = $(TEST_SRC)/test_model$(EXE)
ATTENTION = $(TEST_SRC)/test_attention$(EXE)
MAIN = shakespeare$(EXE)
TOY_TEST = $(TEST_SRC)/toy_test$(EXE)

.PHONY: test run toy clean

test: $(MATRIX) $(ACTIVATIONS) $(VOCAB) $(MODEL) $(ATTENTION)
	./$(MATRIX)
	./$(ACTIVATIONS)
	./$(VOCAB)
	./$(MODEL)
	./$(ATTENTION)

$(ATTENTION): $(TEST_SRC)/test_attention.c $(SRC)/attention.c $(SRC)/attention.h $(SRC)/activations.c $(SRC)/activations.h $(SRC)/matrices.c $(SRC)/matrices.h
	$(CC) $(CFLAGS) -o $(ATTENTION) $(TEST_SRC)/test_attention.c $(SRC)/attention.c $(SRC)/activations.c $(SRC)/matrices.c -lm

run: $(MAIN)
	./$(MAIN) $(ARGS)

toy: $(TOY_TEST)
	./$(TOY_TEST) $(ARGS)

clean:
	$(RM) $(MATRIX) $(ACTIVATIONS) $(VOCAB) $(MODEL) $(ATTENTION) $(MAIN) $(TOY_TEST)

$(TOY_TEST): $(TEST_SRC)/toy_test.c $(SRC)/model.c $(SRC)/model.h $(SRC)/feed_forward.c $(SRC)/feed_forward.h $(SRC)/attention.c $(SRC)/attention.h $(SRC)/activations.c $(SRC)/activations.h $(SRC)/vocab.c $(SRC)/vocab.h $(SRC)/matrices.c $(SRC)/matrices.h $(SRC)/generate.c $(SRC)/generate.h
	$(CC) $(CFLAGS) -o $(TOY_TEST) $(TEST_SRC)/toy_test.c $(SRC)/model.c $(SRC)/feed_forward.c $(SRC)/attention.c $(SRC)/activations.c $(SRC)/vocab.c $(SRC)/matrices.c $(SRC)/generate.c -lm

$(MAIN): $(SRC)/main.c $(SRC)/model.c $(SRC)/model.h $(SRC)/feed_forward.c $(SRC)/feed_forward.h $(SRC)/attention.c $(SRC)/attention.h $(SRC)/activations.c $(SRC)/activations.h $(SRC)/vocab.c $(SRC)/vocab.h $(SRC)/matrices.c $(SRC)/matrices.h $(SRC)/generate.c $(SRC)/generate.h
	$(CC) $(CFLAGS) -o $(MAIN) $(SRC)/main.c $(SRC)/model.c $(SRC)/feed_forward.c $(SRC)/attention.c $(SRC)/activations.c $(SRC)/vocab.c $(SRC)/matrices.c $(SRC)/generate.c -lm

$(MATRIX): $(TEST_SRC)/test_matrix.c $(SRC)/matrices.c $(SRC)/matrices.h
	$(CC) $(CFLAGS) -o $(MATRIX) $(TEST_SRC)/test_matrix.c $(SRC)/matrices.c

$(ACTIVATIONS): $(TEST_SRC)/test_activations.c $(SRC)/activations.c $(SRC)/activations.h $(SRC)/matrices.c $(SRC)/matrices.h
	$(CC) $(CFLAGS) -o $(ACTIVATIONS) $(TEST_SRC)/test_activations.c $(SRC)/activations.c $(SRC)/matrices.c -lm

$(VOCAB): $(TEST_SRC)/test_vocab.c $(SRC)/vocab.c $(SRC)/vocab.h $(SRC)/matrices.c $(SRC)/matrices.h
	$(CC) $(CFLAGS) -o $(VOCAB) $(TEST_SRC)/test_vocab.c $(SRC)/vocab.c $(SRC)/matrices.c

$(MODEL): $(TEST_SRC)/test_model.c $(SRC)/model.c $(SRC)/model.h $(SRC)/feed_forward.c $(SRC)/feed_forward.h $(SRC)/attention.c $(SRC)/attention.h $(SRC)/activations.c $(SRC)/activations.h $(SRC)/vocab.c $(SRC)/vocab.h $(SRC)/matrices.c $(SRC)/matrices.h $(SRC)/generate.c $(SRC)/generate.h
	$(CC) $(CFLAGS) -o $(MODEL) $(TEST_SRC)/test_model.c $(SRC)/model.c $(SRC)/feed_forward.c $(SRC)/attention.c $(SRC)/activations.c $(SRC)/vocab.c $(SRC)/matrices.c $(SRC)/generate.c -lm
