"""Module for plotting WR training curves, and WR against benchmarks given sets of matchups."""

from matplotlib import pyplot as plt


def plot_training_curve(episodes, rewards):
    plt.plot(episodes, rewards)
    plt.xlabel("Episodes")
    plt.ylabel("Rewards")
    plt.title("Training Curve")
    plt.show()


"""
Need to include:
histogram WRs of pairings against benchmarks
Graph of WR against benchmarks against different model benchmarks (engine, random, etc..)
Recorded videos of headless checkers draws, shortest games, longest games, etc...
TD(lambda) vs DQN on comperable sets of episodes trained
Need to be invariant of who starts (black/white)
"""
