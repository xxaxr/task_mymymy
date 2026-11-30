


















const TooltipWrapper = (props) => {
    const { text, children, className, align } = props;
    const [show, setShow] = React.useState(false);
    const [pos, setPos] = React.useState({ top: 0, left: 0 });
    const triggerRef = React.useRef(null);

    const handleEnter = () => {
        if (triggerRef.current) {
            const rect = triggerRef.current.getBoundingClientRect();
            setPos({ top: rect.top + (rect.height / 2), left: rect.right + 10 });
            setShow(true);
        }
    };

    return React.createElement('div', {
        ref: triggerRef,
        className: className,
        onMouseEnter: handleEnter,
        onMouseLeave: () => setShow(false)
    },
        children,
        show && ReactDOM.createPortal(
            React.createElement('div', {
                className: 'portal-tooltip',
                style: {
                    top: pos.top,
                    left: pos.left,
                    transform: align === 'bottom' ? 'translateY(-92%)' : 'translateY(-50%)'
                }
            },
                React.createElement('div', {
                    className: 'portal-tooltip-arrow',
                    style: align === 'bottom' ? { top: '92%' } : {}
                }),
                text
            ),
            document.body
        )
    );
};
