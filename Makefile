##
## EPITECH PROJECT, 2026
## my_torch
## File description:
## Makefile
##

NAME	=	my_torch_analyzer

all:
	@chmod +x $(NAME) my_torch_generator

clean:
	@find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	@rm -rf .pytest_cache

fclean: clean

re: fclean all

tests_run:
	@python3 -m unittest discover -s tests -v

.PHONY: all clean fclean re tests_run
