/**
 * The pipeline panel: each stage of a tick in order, with a switch for the stage and
 * for each coupling that carries one stage's output into the next.
 */
export interface Stage {
  name: string;
  detail: () => string;
  get: () => boolean;
  set: (on: boolean) => void;
  couplings?: { name: string; get: () => boolean; set: (on: boolean) => void }[];
}

export class StagesPanel {
  readonly element: HTMLDivElement;
  private readonly details: { el: HTMLElement; stage: Stage }[] = [];

  constructor(stages: Stage[]) {
    this.element = document.createElement('div');
    this.element.className = 'panel stages';
    const title = document.createElement('div');
    title.className = 'panel-title';
    title.textContent = 'Pipeline (one tick)';
    this.element.append(title);
    stages.forEach((stage, i) => {
      const row = document.createElement('div');
      row.className = 'stage';
      const label = document.createElement('label');
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.checked = stage.get();
      box.addEventListener('change', () => stage.set(box.checked));
      const name = document.createElement('span');
      name.className = 'stage-name';
      name.textContent = stage.name;
      label.append(box, name);
      const detail = document.createElement('div');
      detail.className = 'stage-detail';
      this.details.push({ el: detail, stage });
      row.append(label, detail);
      for (const c of stage.couplings ?? []) {
        const cl = document.createElement('label');
        cl.className = 'coupling';
        const cb = document.createElement('input');
        cb.type = 'checkbox';
        cb.checked = c.get();
        cb.addEventListener('change', () => c.set(cb.checked));
        cl.append(cb, document.createTextNode(c.name));
        row.append(cl);
      }
      this.element.append(row);
      if (i < stages.length - 1) {
        const arrow = document.createElement('div');
        arrow.className = 'stage-arrow';
        arrow.textContent = '↓';
        this.element.append(arrow);
      }
    });
  }

  refresh() {
    for (const { el, stage } of this.details) el.textContent = stage.detail();
  }
}
