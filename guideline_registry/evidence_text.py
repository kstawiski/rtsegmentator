"""What the clinician checks in the paper when the program could not prove an instruction."""

# The encoder's definition of each code is in guidelines/protocols/README.md.
WHAT_TO_CHECK = {
    "table_header": "The value comes from a table or from more than one sentence. "
                    "Check the row and column heading, or the neighbouring sentence, in the paper.",
    "direction_implied": "The cited sentence does not state this direction directly. "
                         "Check in the paper that the distance applies in this direction.",
    "border_orientation": "The cited sentence names more than one level or direction. "
                          "Check in the paper which one is the border and which one is the landmark.",
    "negation_not_applicable": "The cited sentence contains a negation or an exception. "
                               "Check in the paper that it does not concern this instruction.",
    "bound_not_applicable": "The cited sentence uses “around” or “about” for something other than the distance. "
                            "Check in the paper that the distance is not approximate.",
    "fraction": "The paper prints this distance as a fraction. Check that the number in the plan is the same.",
    "spelled_number": "The paper writes this distance in words. Check the number and the unit.",
    "spelled_range": "The paper writes this range fully or partly in words. Check both ends and the unit.",
    "two_bounds": "The paper gives the smallest and the largest distance separately. Check both limits.",
    "zero_words": "The paper says in words that there is no margin. "
                  "Check which structure and which direction this concerns.",
    "other_quantity": "The cited sentence also contains a number that is not a distance. "
                      "Check in the paper which number is the distance.",
    "separated_options": "The paper gives several distances with text between them. "
                         "Check when each distance applies.",
    "respectively": "The cited sentence assigns several values with the word “respectively”. "
                    "Check in the paper which value belongs here.",
    "evaluation": "The cited sentence calls a distance insufficient, too small or too large. "
                  "Check in the paper which distance the guideline recommends.",
    "past_practice": "The cited sentence reports what was done before. "
                     "Check in the paper whether the guideline recommends this distance now.",
    "question": "The cited sentence asks a question. Check in the paper how the guideline answers it.",
    "option_context": "The cited sentence uses a word such as “may” or “could”. "
                      "Check in the paper what is optional, the distance itself or another part of the instruction.",
    "addition": "The cited sentence adds one distance to another. Check in the paper what this distance is added to.",
    "figure": "The cited sentence refers to a figure or a scale bar. "
              "Look at the figure and check that the number is a recommended distance.",
    "other_length": "The cited sentence gives more than one distance. "
                    "Check in the paper which one belongs to this structure and direction.",
    "threshold": "The cited sentence also gives a limit for another number or a stage. "
                 "Check in the paper that this limit does not apply to the distance.",
    "other": "The program could not check this instruction. "
             "Read the whole passage in the paper and confirm the structure, the direction and the distance.",
}


def what_to_check(codes):
    return [WHAT_TO_CHECK[code] for code in ([codes] if isinstance(codes, str) else codes)]
