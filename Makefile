CC = gcc
SRC = src
CPU = cpu
GPU = gpu
TEST_SRC = tests
CFLAGS = -Wall -Wextra -O2 -I$(SRC) -I$(CPU) -I$(GPU)
OPENMP ?= -fopenmp
.DEFAULT_GOAL := test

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
CUDA_TEST = test_cuda$(EXE)
MODEL_SOURCES = $(CPU)/model.c $(CPU)/feed_forward.c $(CPU)/attention.c $(CPU)/activations.c $(CPU)/matrices.c $(SRC)/vocab.c
MODEL_HEADERS = $(SRC)/model.h $(CPU)/feed_forward.h $(CPU)/attention.h $(CPU)/activations.h $(CPU)/matrices.h $(SRC)/vocab.h
GPU_HOST = $(SRC)/gpu_trainer.c
GPU_HEADERS = $(SRC)/gpu_trainer.h $(GPU)/slmx_cuda.h

.PHONY: test run toy clean cuda cuda-test

cuda: $(MAIN) slmx_cuda.dll

slmx_cuda.dll: $(GPU)/slmx_cuda.cu $(GPU)/slmx_cuda.h $(GPU)/build.ps1
	powershell -NoProfile -ExecutionPolicy Bypass -File $(GPU)/build.ps1

cuda-test: $(CUDA_TEST) slmx_cuda.dll
	./$(CUDA_TEST)

$(CUDA_TEST): $(TEST_SRC)/test_cuda.c $(MODEL_SOURCES) $(MODEL_HEADERS) $(GPU_HOST) $(GPU_HEADERS)
	$(CC) $(CFLAGS) $(OPENMP) -o $@ $(TEST_SRC)/test_cuda.c $(MODEL_SOURCES) $(GPU_HOST) -lm

test: $(MATRIX) $(ACTIVATIONS) $(VOCAB) $(MODEL) $(ATTENTION)
	./$(MATRIX)
	./$(ACTIVATIONS)
	./$(VOCAB)
	./$(MODEL)
	./$(ATTENTION)

$(ATTENTION): $(TEST_SRC)/test_attention.c $(CPU)/attention.c $(CPU)/attention.h $(CPU)/activations.c $(CPU)/activations.h $(CPU)/matrices.c $(CPU)/matrices.h
	$(CC) $(CFLAGS) -o $(ATTENTION) $(TEST_SRC)/test_attention.c $(CPU)/attention.c $(CPU)/activations.c $(CPU)/matrices.c -lm

run: $(MAIN)
	./$(MAIN) $(ARGS)

toy: $(TOY_TEST)
	./$(TOY_TEST) $(ARGS)

clean:
	$(RM) $(MATRIX) $(ACTIVATIONS) $(VOCAB) $(MODEL) $(ATTENTION) $(MAIN) $(TOY_TEST) $(CUDA_TEST) slmx_cuda.dll slmx_cuda.lib slmx_cuda.exp

$(TOY_TEST): $(TEST_SRC)/toy_test.c $(CPU)/model.c $(SRC)/model.h $(CPU)/feed_forward.c $(CPU)/feed_forward.h $(CPU)/attention.c $(CPU)/attention.h $(CPU)/activations.c $(CPU)/activations.h $(SRC)/vocab.c $(SRC)/vocab.h $(CPU)/matrices.c $(CPU)/matrices.h $(SRC)/generate.c $(SRC)/generate.h
	$(CC) $(CFLAGS) $(OPENMP) -o $(TOY_TEST) $(TEST_SRC)/toy_test.c $(CPU)/model.c $(CPU)/feed_forward.c $(CPU)/attention.c $(CPU)/activations.c $(SRC)/vocab.c $(CPU)/matrices.c $(SRC)/generate.c -lm

$(MAIN): $(SRC)/main.c $(MODEL_SOURCES) $(MODEL_HEADERS) $(SRC)/generate.c $(SRC)/generate.h $(GPU_HOST) $(GPU_HEADERS)
	$(CC) $(CFLAGS) $(OPENMP) -o $@ $(SRC)/main.c $(MODEL_SOURCES) $(SRC)/generate.c $(GPU_HOST) -lm

$(MATRIX): $(TEST_SRC)/test_matrix.c $(CPU)/matrices.c $(CPU)/matrices.h
	$(CC) $(CFLAGS) -o $(MATRIX) $(TEST_SRC)/test_matrix.c $(CPU)/matrices.c

$(ACTIVATIONS): $(TEST_SRC)/test_activations.c $(CPU)/activations.c $(CPU)/activations.h $(CPU)/matrices.c $(CPU)/matrices.h
	$(CC) $(CFLAGS) -o $(ACTIVATIONS) $(TEST_SRC)/test_activations.c $(CPU)/activations.c $(CPU)/matrices.c -lm

$(VOCAB): $(TEST_SRC)/test_vocab.c $(SRC)/vocab.c $(SRC)/vocab.h $(CPU)/matrices.c $(CPU)/matrices.h
	$(CC) $(CFLAGS) -o $(VOCAB) $(TEST_SRC)/test_vocab.c $(SRC)/vocab.c $(CPU)/matrices.c

$(MODEL): $(TEST_SRC)/test_model.c $(CPU)/model.c $(SRC)/model.h $(CPU)/feed_forward.c $(CPU)/feed_forward.h $(CPU)/attention.c $(CPU)/attention.h $(CPU)/activations.c $(CPU)/activations.h $(SRC)/vocab.c $(SRC)/vocab.h $(CPU)/matrices.c $(CPU)/matrices.h $(SRC)/generate.c $(SRC)/generate.h
	$(CC) $(CFLAGS) $(OPENMP) -o $(MODEL) $(TEST_SRC)/test_model.c $(CPU)/model.c $(CPU)/feed_forward.c $(CPU)/attention.c $(CPU)/activations.c $(SRC)/vocab.c $(CPU)/matrices.c $(SRC)/generate.c -lm
