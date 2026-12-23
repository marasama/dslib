TRAIN = dataset_train.csv
TEST = dataset_test.csv
WEIGHTS = weights.csv
RUN = cargo run --release --quiet --bin

all:
	cargo build --release

describe histogram scatter_plot pair_plot logreg_train:
	$(RUN) $@ -- $(TRAIN)

$(WEIGHTS):
	$(RUN) logreg_train -- $(TRAIN)

logreg_predict: $(WEIGHTS)
	$(RUN) $@ -- $(TEST) $(WEIGHTS)

test:
	cargo test --release --lib

clean:
	cargo clean

fclean: clean
	rm -f $(WEIGHTS) houses.csv

re: fclean all

.PHONY: all describe histogram scatter_plot pair_plot logreg_train logreg_predict test clean fclean re
