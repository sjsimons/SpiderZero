from nnet import SpiderSolitaireModel
from env import Environment
import torch
def main():

    # Set the device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device = 'cpu'

    # Initialize the agent (SpiderSolitaireModel)
    agent = SpiderSolitaireModel(num_stacks=10,device=device)
    
    # Create the environment
    env = Environment(num_stacks=10, num_suits=1, device=device)
    env.reset()

    for _ in range(5):

        examples = []

        for n in range(2):
            examples.extend(env.simulate(agent, max_steps=100))
            print(env.eval)
        agent.nn_train(examples, batch_size=16, epochs=20)

        examples = []



if __name__ == "__main__":
    main()
