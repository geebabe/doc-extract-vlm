'use client';

import { DocumentType } from '@/types/ocr';

const DOC_TYPE_OPTIONS: { value: DocumentType; label: string; icon: string; description: string }[] = [
  { value: 'id_card', label: 'ID Card', icon: '🪪', description: 'Vietnamese ID / CCCD' },
  { value: 'invoice', label: 'Invoice', icon: '🧾', description: 'VAT invoices & receipts' },
  { value: 'others', label: 'General', icon: '📄', description: 'Standard fallback' },
  { value: 'custom', label: 'Custom', icon: '⚡', description: 'Runtime JSON Schema' },
];

interface DocumentTypeSelectorProps {
  value: DocumentType;
  onChange: (value: DocumentType) => void;
  customSchema?: string;
  onCustomSchemaChange?: (schema: string) => void;
  disabled?: boolean;
}

export default function DocumentTypeSelector({
  value,
  onChange,
  customSchema = '{\n  "hospital_name": "Name of hospital",\n  "total_amount": "Total bill amount"\n}',
  onCustomSchemaChange,
  disabled = false,
}: DocumentTypeSelectorProps) {
  return (
    <div className="flex flex-col gap-2">
      <label className="text-xs font-semibold uppercase tracking-widest text-white/40">
        Document Type
      </label>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        {DOC_TYPE_OPTIONS.map((opt) => {
          const isActive = value === opt.value;
          return (
            <button
              key={opt.value}
              type="button"
              onClick={() => !disabled && onChange(opt.value)}
              disabled={disabled}
              className={`
                flex flex-col items-center gap-1 px-2.5 py-2.5 rounded-xl border text-center
                transition-all duration-200 text-xs font-medium
                ${isActive
                  ? 'border-indigo-500 bg-indigo-500/20 text-white shadow-lg shadow-indigo-500/10'
                  : 'border-white/10 bg-white/5 text-white/60 hover:border-white/30 hover:bg-white/10 hover:text-white'
                }
                ${disabled ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'}
              `}
            >
              <span className="text-lg">{opt.icon}</span>
              <span className="leading-tight font-semibold">{opt.label}</span>
              <span className="text-[10px] text-white/40 leading-tight">{opt.description}</span>
            </button>
          );
        })}
      </div>

      {value === 'custom' && (
        <div className="mt-2 flex flex-col gap-1.5 animate-in fade-in duration-200">
          <label className="text-[11px] font-medium text-indigo-300 flex items-center justify-between">
            <span>Custom JSON Schema / Target Fields:</span>
            <span className="text-[10px] text-white/40">JSON key-description mapping</span>
          </label>
          <textarea
            rows={4}
            value={customSchema}
            onChange={(e) => onCustomSchemaChange?.(e.target.value)}
            disabled={disabled}
            placeholder='{"field_name": "Description of field to extract"}'
            className="w-full font-mono text-xs p-2.5 rounded-xl bg-black/50 border border-white/15 text-indigo-100 placeholder-white/20 focus:outline-none focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500"
          />
        </div>
      )}
    </div>
  );
}
