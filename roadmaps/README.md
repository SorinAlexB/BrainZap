# Career roadmaps

The data behind the **Roadmaps** page in the reader (`/roadmaps`). Each roadmap is drawn as a vertical tree: a trunk of core stages, topics branching off each stage, and specialisations growing from the bottom. Every topic links to where you learn it.

The nine roadmaps cover every topic on the matching [roadmap.sh](https://roadmap.sh) roadmap, and add stages, specialisations, projects, milestones, certifications and links into the BrainZap books.

## Files

| File | What it holds |
| --- | --- |
| `config.yaml` | Tab order, and which stack each chapter-code letter points to |
| `<id>.yaml` | One roadmap |
| `resources.yaml` | Free resources, referenced as `@id` |
| `books.yaml` | Chapter titles of books in the owner's own library, referenced as `CODE:chapter`. The books themselves are not in the repository |

## Roadmap format

```yaml
id: backend                # must match the file name and config.yaml
name: Backend
blurb: One or two sentences.
core:                      # the trunk, top to bottom
  - title: How the web works
    weeks: 3               # at about 10 hours a week
    shared_with:           # optional: the same stage in another roadmap
      - { roadmap: network, stage: 3 }
    topics:
      - name: HTTP in depth
        depth: master      # know | use | master
        covers: [Methods and status codes, caching headers]
        learn: [c1.1, DDIA:4, "@mdnhttp"]
    project: A small thing to build.
    levels: [Code level: ...]
    milestone: When you are ready to move on.
    certs: [Optional certifications]
specialisations:           # branches below the trunk
  - title: SOC analyst
    builds_on: Builds on core 8 and 9
    roles: SOC analyst, detection engineer
    certs: [...]
    stages:
      - title: Triage
        topics: [...]      # same topic format
```

## Link codes in `learn`

- `c7.2`: the BrainZap cookbook, part 7, chapter 2 (`config.yaml` maps `c` to its stack). Links in the reader once the chapter's README.md exists, and shows "coming soon" until then.
- `m13.12`: the ML/AI book, part 13, chapter 12.
- `DDIA:5`: chapter 5 of a book in `books.yaml`.
- `@owasp10`: a free resource in `resources.yaml`.

`npm run build` in `server/` packs this folder into `content/generated/roadmaps.json`. An unknown code or a `shared_with` that points at a missing stage fails the build.
