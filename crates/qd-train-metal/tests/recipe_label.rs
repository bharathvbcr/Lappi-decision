//! A Metal row is labelled from the two ledger constants, never torch's `master` (Fable's
//! board-sweep ruling 2h): a full fine-tune `METAL_FULL_FT_OPTIMIZER_RECIPE` (`f32`), a LoRA run
//! `LORA_OPTIMIZER_RECIPE` (`lora`). `run.rs` builds the row only on macOS with a GPU, so the
//! check here reads its source: the label must come from those constants, and no literal
//! `"master"` may be written beside `optimizer_recipe`.

#[test]
fn run_rs_labels_the_recipe_from_the_two_constants() {
    let src = include_str!("../src/run.rs");
    let squashed: String = src.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        squashed.contains("optimizer_recipe: optimizer_recipe.into()")
            && squashed.contains(
                "let optimizer_recipe = if a.lora.is_some() { LORA_OPTIMIZER_RECIPE } else { \
                 METAL_FULL_FT_OPTIMIZER_RECIPE };"
            ),
        "run.rs must label the recipe with qd_train::ledger's LORA_OPTIMIZER_RECIPE or \
         METAL_FULL_FT_OPTIMIZER_RECIPE"
    );
    for line in src.lines().filter(|l| l.contains("optimizer_recipe")) {
        assert!(
            !line.contains("\"master\""),
            "a Metal row labelled master: {line}"
        );
    }
}
