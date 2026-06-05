from pathlib import Path

from house_price_model import DATA_FILE, MODEL_FILE, load_model, predict_price, train_model

BOOLEAN_OPTIONS = ["yes", "no"]
FURNISHING_OPTIONS = ["furnished", "semi-furnished", "unfurnished"]


def prompt_int(prompt_text: str, default: int | None = None) -> int:
    while True:
        prompt = f"{prompt_text}"
        if default is not None:
            prompt += f" [{default}]"
        prompt += ": "
        value = input(prompt).strip()
        if not value and default is not None:
            return default
        if value.isdigit():
            return int(value)
        print("Please enter a valid integer.")


def prompt_choice(prompt_text: str, options: list[str], default: str | None = None) -> str:
    choices = "/".join(options)
    while True:
        prompt = f"{prompt_text} ({choices})"
        if default is not None:
            prompt += f" [{default}]"
        prompt += ": "
        value = input(prompt).strip().lower()
        if not value and default is not None:
            return default
        if value in options:
            return value
        print(f"Please choose one of: {choices}.")


def collect_sample() -> dict:
    print("\nEnter house features for prediction:")
    print("------------------------------------")

    return {
        "area": prompt_int("Area (sq ft)"),
        "bedrooms": prompt_int("Bedrooms"),
        "bathrooms": prompt_int("Bathrooms"),
        "stories": prompt_int("Stories"),
        "mainroad": prompt_choice("Main road access", BOOLEAN_OPTIONS, "yes"),
        "guestroom": prompt_choice("Guestroom", BOOLEAN_OPTIONS, "no"),
        "basement": prompt_choice("Basement", BOOLEAN_OPTIONS, "no"),
        "hotwaterheating": prompt_choice("Hot water heating", BOOLEAN_OPTIONS, "no"),
        "airconditioning": prompt_choice("Air conditioning", BOOLEAN_OPTIONS, "yes"),
        "parking": prompt_int("Parking spots", 1),
        "prefarea": prompt_choice("Preferred area", BOOLEAN_OPTIONS, "yes"),
        "furnishingstatus": prompt_choice(
            "Furnishing status", FURNISHING_OPTIONS, "furnished"
        ),
    }


def main() -> None:
    if not MODEL_FILE.exists():
        print("No saved model found. Training a new model from dataset...")
        train_model()

    model = load_model()

    while True:
        sample = collect_sample()
        price = predict_price(model, sample)

        print("\nPredicted house price:")
        print("----------------------")
        print(f"₹ {price:,.2f}")

        again = input("\nPredict another house? (yes/no) [no]: ").strip().lower()
        if again not in ("yes", "y"):
            print("Goodbye!")
            break


if __name__ == "__main__":
    main()
