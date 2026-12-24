# Output contract

- `validator.py`: the fields every MQTT message must have in each mode; the runtime checks every message with it.
- `samples/`: standard cases with an input, the expected output and the allowed error (`tolerance`; box coordinates allow 1 pixel).

The samples describe model outputs, not images, so no photos of people are needed:

- `faces`: boxes `[left, top, right, bottom]` in the 640x640 detector input.
- `attribute_logits`: 18 values per face, as returned by the attribute model.
- `landmarks`: positions in the 192x192 landmark input for the eye and mouth points; all other points are at the centre.
- `ortho6d`: the 6 values returned by the head pose model.

They check everything between the models and the published message, on any CPU. Accuracy of the models themselves is not covered.

`tests/test_contract_samples.py` runs them against `core/`. Another implementation, such as the C++ apps for reCamera 2002, can feed the same values into its own post-processing and compare with `expected`.
