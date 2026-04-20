from training.trainer import Trainer

def main():
    trainer = Trainer(T=50, sigma=0.0)

    logger = trainer.train(episodes=2000)

    logger.save("results_sanity.npy")
    print("Sanity check complete.")

if __name__ == "__main__":
    main()