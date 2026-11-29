import pymupdf


def find_first(page, patterns, clip=None):
    """Return the first matching text rectangle from a list of patterns."""
    for pattern in patterns:
        locations = page.search_for(pattern, clip=clip)
        if locations:
            return locations[0]
    return None


async def queueingQuestionRect(file, filetype):
    doc = pymupdf.open(stream=file, filetype=filetype)

    question_points = []
    part3_found = False

    for page_index in range(len(doc)):
        page = doc[page_index]

        # Find "Phần III"
        part3_rect = find_first(
            page,
            ["Phần III", "PHẦN III", "phần III"]
        )

        if part3_rect:
            part3_found = True

            # Start searching questions below "Phần III"
            search_clip = pymupdf.Rect(
                0,
                part3_rect.y1,
                page.rect.width,
                page.rect.height
            )

            for f in range(page_index, len(doc)):
                if len(question_points) >= 7:
                    break

                current_page = doc[f]

                for ques_num in range(1, 7):
                    clip = search_clip if f == page_index else None

                    ques_rect = find_first(
                        current_page,
                        [
                            f"Câu {ques_num}",
                            f"CÂU {ques_num}",
                            f"câu {ques_num}",
                        ],
                        clip=clip
                    )

                    print(f"Trang {f + 1}")
                    print(
                        f"Câu {ques_num} vị trí "
                        f"{[ques_rect] if ques_rect else []}"
                    )

                    if ques_rect:
                        question_points.append({
                            "y": ques_rect.y0,
                            "page": f
                        })

            break

    if not part3_found:
        doc.close()
        return doc, []

    if not question_points:
        doc.close()
        return doc, []

    # Find the end marker after the questions
    last_point = question_points[-1]
    end_page = last_point["page"]

    end_rect = find_first(
        doc[end_page],
        ["hết", "Hết", "HỂT", "HẾT"]
    )

    if end_rect:
        question_points.append({
            "y": end_rect.y0,
            "page": end_page
        })

    # Build question rectangles
    question_rect_queue = []

    for i in range(len(question_points) - 1):
        start = question_points[i]
        end = question_points[i + 1]

        if start["page"] == end["page"]:
            page = doc[start["page"]]

            rect = pymupdf.Rect(
                0,
                start["y"],
                page.rect.width,
                end["y"]
            )

            question_rect_queue.append({
                "rect": rect,
                "page": start["page"]
            })

        else:
            # Question starts on start["page"] and continues onto
            # one or more subsequent pages.
            start_page = doc[start["page"]]

            question_rect_queue.append({
                "rect": pymupdf.Rect(
                    0,
                    start["y"],
                    start_page.rect.width,
                    start_page.rect.height
                ),
                "page": start["page"]
            })

            # Add full intermediate pages
            for page_index in range(start["page"] + 1, end["page"]):
                page = doc[page_index]

                question_rect_queue.append({
                    "rect": pymupdf.Rect(
                        0,
                        0,
                        page.rect.width,
                        page.rect.height
                    ),
                    "page": page_index
                })

            # Add final page up to the next question
            end_page_obj = doc[end["page"]]

            question_rect_queue.append({
                "rect": pymupdf.Rect(
                    0,
                    0,
                    end_page_obj.rect.width,
                    end["y"]
                ),
                "page": end["page"]
            })

    return doc, question_rect_queue


async def getQuestionsArray(doc, rect_queue):
    text_array = []

    for item in rect_queue:
        page = doc[item["page"]]
        rect = item["rect"]

        text = page.get_text("text", clip=rect)
        text_array.append(text)

    return text_array